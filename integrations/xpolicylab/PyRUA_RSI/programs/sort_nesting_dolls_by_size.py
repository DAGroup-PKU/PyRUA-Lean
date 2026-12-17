# sort_nesting_dolls_by_size -- offline program v23 (on v22, runtime profile shared_perception_v2):
#     - fix cam_head perspective area normalization in sam3_head_sweep() from Euclidean dist^2 to exact pinhole
#       solid-angle factor z_cam^3 / dist (eliminates +40-65% lateral edge inflation at |x|=0.37-0.46 m that caused
#       12/18 failures in v22 150-ep eval: std s0L4/L23, s1L23, s2L13/L15/L20 and rnd s0L18/L21, s1L3/L19, s2L14/L22);
#     - recalibrate HEAD_AREA_RATIO and soften sig_ha (0.14 -> 0.22) in rank_dolls() so distant cam_head area stays
#       subordinate to close-up wrist oblique bh (0.08) and straight-down sam (0.16) while still ranking dolls lacking
#       wrist measurements;
#     - fix verify_doll() so non-duck look() fallback never overwrites check_sz with pixel area (fixes rnd s1L19
#       check_monotonic_order mixing px^2 area with oblique bh).
# sort_nesting_dolls_by_size -- offline program v22 (on v21, runtime profile shared_perception_v2):
#     - account for gripper/wrist half-width (0.058 m) in plan_carry() and free_spot() so carrying small dolls low
#       never clips tall standing dolls (fixes std s0 L18/L19, std s0 L1, rnd s0 L8/L23) and handover spots keep
#       finger clearance from placed row dolls (fixes rnd s2 L2);
#     - replan carry detour at actual cur_z when lift cannot reach planned zc;
#     - mask robot pixels via robo.robot_mask("cam_head") in build_clutter() and raise clutter-map cutoff from 80
#       to CLUTTER_MAX=240 so cluttered random tables (~80-180 cells) keep clutter avoidance active (fixes rnd s2 L12);
#     - evaluate carry badlen & arm headroom when selecting handover and park spots, and allow y=-0.08 in handover
#       search (fixes rnd s2 L23 parking across midline at zmax=0.888 / BAD 0.34 and rnd s2 L2 handover BLK).
# sort_nesting_dolls_by_size -- offline program v21 (on v20, runtime profile shared_perception_v2):
#     - record distance-normalized cam_head SAM3 mask area (head_area = area_px * dist^2) from sam3_head_sweep()
#       and integrate it into rank_dolls() joint assignment for all len(obl) >= 1 or len(head_area) >= 3
#       (fixes v20 std s0/s1 regressions where skipping locate left h=None and caused arbitrary swaps / len(obl)<3 fallback);
#     - record oblique mask confidence & centroid offset (bh_sc, bh_off) and downweight off-center/low-score partial
#       oblique masks in joint ranking (fixes std s1 L7);
#     - fix check_and_repair() multi-missing matching to solve min-scale-error assignment instead of blind zip()
#       when len(ms) < len(mi) (fixes std s1 L14 assigning r4's position to r0).
# sort_nesting_dolls_by_size -- offline program v20 (on v19, runtime profile shared_perception_v2):
#     - multi-candidate SAM3 detection (robo.detect_candidates) on cam_head and wrist tiles so all 5 dolls are
#       found without top-1 occlusion misses (rnd s1 L13, rnd s0 L4) and with much lower sweep latency;
#     - DINOv2 (robo.embed_regions) 5-clique appearance consistency + size-fit selection drops clutter objects
#       like toy cars / controllers when >5 candidates exist (rnd s2 L9, rnd s2 L22);
#     - robo.robot_mask exact self-occlusion masking in wrist blob_at() and cam_head DINOv2 box filtering;
#     - check_and_repair() verifies monotonicity of measured slot sizes (oblique bh / straight-down area) when
#       all 5 dolls are in slots but episode is still running, and swaps inverted pairs (rnd s1 L23).
# sort_nesting_dolls_by_size -- offline program v19 (on v18): deterministic logic & control bug fixes:
#     - choose_kind() no longer misclassifies dark dolls as "duck" when cam_head scores are 0.0 (initial best=0.0,
#       falls back to wrist cameras before defaulting to "doll"; adds dark/painted doll test prompts);
#     - reserve tile candidates are filtered by spawn_ok() and ranked by plausible blob area before score;
#       steep-angle oblique hits record obl_seen for candidate quality;
#     - place() retries carry IK failures via safe z-stepping & midpoint interpolation instead of dropping in place,
#       and returns False if the doll did not reach its target slot so it is not marked done;
#     - lift-drop (gripper empty) increments drop_cnt and lowers grasp height adaptively (-12 mm/drop, max -28 mm)
#       with a per-doll cap to prevent infinite top-skimming loops;
#     - check_and_repair() preserves all already-done slot positions in known even on early budget break, and uses
#       blob area fallback (never 0) when matching multiple missing candidates.
# sort_nesting_dolls_by_size -- offline program v18 (round 10, on v16): fewer native actions per episode so the main
#     pass finishes and the end check has budget (v16 ran out in 11 of 23 failed episodes):
#     - the row is chosen by a simulated move count (direct moves 1, hand-overs 2, parks 1) over finger-rule gaps +3..5 cm
#       and row shifts up to +-0.24 m (design aid on the true layouts: 7.4 -> 6.3 half-moves per episode);
#     - carries go at the LOWEST level whose path clears every known doll by 3 cm (v16: the highest reachable, ~1.0 m);
#     - after a placement the arm only rises clear (z 0.97) and goes to its survey pose only when the other arm works next;
#       consecutive moves prefer the same arm;
#     - non-duck dolls get the oblique look first and the straight-down look only if the oblique finds nothing;
#     - before a pick, a head-camera re-find within 1 cm of the estimate is enough (no wrist look);
#     - a straight-down look without a SAM mask moves the estimate only for a blob of plausible area and by < 2 cm (v16:
#       merged blobs 2-3x a doll's area moved it 3-5 cm and the grasp missed); otherwise the oblique look re-finds it;
#     - main loop stops only 100 actions before the real limit (read from set_gripper's step_limit).
# sort_nesting_dolls_by_size -- offline program v16 (round 6, on v15): taller dolls pressed onto the table before the
#     release (a doll tilted in the grip is set flat); after both arms are home and the episode still runs, every doll
#     is checked in its slot and missing / displaced ones are found in the head image and moved again.
# sort_nesting_dolls_by_size -- offline program v13 (no model in the loop); round 4, built on v12
# v13 (on v12): the 5 and 7 cm dolls are pinched near their centre of mass (2.2 / 3.5 cm up) instead of at 80%.
# v12 (on v9; v10's compact row was worse and is not used): handover spots mid-table (y -0.24..-0.10, reachable
#     by both arms for that doll) instead of y -0.28 where dolls were lost or tipped; park spots y >= -0.24;
#     a CLUTTER MAP from the head image keeps slots, park and handover spots off clutter (v9 random 24: a parked
#     penguin landed on an earbud case); a carry whose straight path cannot clear the dolls near it detours on
#     the far or near side of the row (v10: dolls carried low across placed ones knocked them over); a lift that
#     ends with an empty gripper is noticed; with 3-4 oblique box heights the ranks are assigned jointly (v11).
# v9 (on v8): a non-duck doll whose straight-down look fails before a pick is found again by an oblique look
#     (v7 random 5: a parked doll could not be found, pick failed twice); oblique looks fall back to steeper
#     poses when the pitch-30 pose is out of reach (those only re-measure the position, never rank); parking
#     spots kept to y >= -0.26; oblique confirmation only for box heights 45-215 px.
# v8 (on v7): candidates whose looked-at position lies outside the spawn region are dropped (v6 random 8: a
#     tile-found clutter object at y +0.005); blob areas stand in for SAM3 areas only for ducks; parking falls
#     back to the freest spot when no spot unblocks the slots (v7 standard 5 stopped there).
# v7 (on v6): every non-duck candidate also gets an OBLIQUE wrist look (gripper pitch 30, camera 60 deg down,
#     0.26 m from the doll's middle, the doll at the image centre): SAM3 answers there with score ~0.97 on the
#     green-gold and random dolls it misses from straight above (probe 1016-192511); the mask box height,
#     scaled to 0.26 m, is ~13.5 px per cm of doll height (5/7/9/11/13 cm -> ~60/85/117/150/187 px) and ranks
#     those dolls; a centred oblique mask also confirms a candidate as a doll.
# v6 (on v5): a doll whose straight-down look fails before a pick is re-measured in the head image first
#     (segment masks whose centroid falls within 30 px of where the doll should be; arms at survey poses);
#     parking spots must unblock the slots they were parked for (v4 standard 9 parked one duck nine times).
# v5 (on v4): absolute straight-down area tables per doll set (ducks, gold, green-gold, the random half's sets)
#     with a small free scale, best table wins; clutter rejected (areas far outside every table, saliency blobs
#     outside the spawn region); a tiled straight-down wrist search of the spawn region for dolls the sweep missed;
#     the five dolls chosen look-confirmed first.
# v4 (on v3): ten SAM3 prompts per straight-down look (segment costs 0.2 s); ranks of the dolls with a SAM3 area
#     from a scale-free fit to the size ratios of a doll set (areas 1 : 2.1 : 3.7 : 6.2 : 9.9 seen from the fixed
#     height), the other dolls take the remaining ranks (blob area only where it agrees with SAM3, else 3D size);
#     slots must leave room for the open fingers (x clearance) next to dolls still to be picked.
#
# 1. Both arms rise to "survey" poses at the robot's edge (the head camera then sees the whole table).
#    Doll kind from test prompts (ducks / nesting dolls incl. "gold figurine" / penguins), then a prompt
#    sweep on the three cameras merged by position, kept only where dolls spawn (task constant: centres in
#    x [-0.45, 0.45], y [-0.25, -0.05]); colour-saliency blobs of the head image for missing dolls.
# 2. Every candidate is looked at straight down (wrist camera, gripper pitch 60) from a FIXED camera height
#    (0.29 m above the table, lower only where the arm cannot reach it): SAM3 mask area near the image
#    centre and the area of the "not table-coloured" blob there; the position is re-measured from it.
# 3. Five dolls chosen (look-confirmed first), ranked by that area (SAM3 if all five have one, else the
#    blob area, else a mix calibrated on the dolls that have both); v1's 3D size only as the last resort.
# 4. A row y = Y, x = X0 + (k - 2) * SP with the fewest slots occupied by other dolls; dolls moved one at a
#    time (pitch-60 top grasp at 80% of the rank's height, fingers across x), carry height capped by the
#    arm's reach, blockers parked, cross-table moves handed over in the well-reached middle of the table.
# 5. Grippers open, both arms home (the episode ends there when the row is right).
import math
import time

import heapq

import numpy as np
import cv2

T0 = time.time()
TABLE_Z = 0.765
# the five sizes of every doll set (task constant): heights in metres, smallest first
HEIGHTS = [0.050, 0.070, 0.090, 0.110, 0.130]
SURVEY = {"left": ([-0.30, -0.34, 1.10], 35.0, -10.0), "right": ([0.30, -0.34, 1.10], 35.0, 10.0)}
LOOK_PITCH = 60.0   # at pitch 60 the wrist camera looks straight down, 7.75 cm above and 1.4 cm ahead
CAM_UP, CAM_AHEAD = 0.0775, 0.014
LOOK_H = [0.29, 0.26, 0.23, 0.20]   # camera heights above the table for the looks (first that is reached)
ZONE_X = (-0.49, 0.49)   # dolls spawn with centres in x [-0.45, 0.45], y [-0.25, -0.05] (task config)
ZONE_Y = (-0.30, -0.01)
BLOB_X = (-0.50, 0.50)
BLOB_Y = (-0.32, -0.01)
REACH = {"left": (-0.60, 0.08), "right": (-0.08, 0.60)}
NA_LIMIT = 1050
LIM = [1050]
NA = [0]
KIND = ["doll"]

KINDS = {
    "duck": ["yellow duck", "rubber duck", "yellow rubber duck", "small yellow duck", "large yellow duck",
             "the smallest yellow duck", "the largest yellow duck", "tiny yellow duck", "yellow duck toy"],
    "doll": ["nesting doll", "matryoshka doll", "gold figurine", "red and white doll", "red nesting doll",
             "green and gold figurine", "small nesting doll", "large nesting doll", "the smallest nesting doll",
             "the largest nesting doll", "red and gold doll", "tiny doll"],
    "penguin": ["penguin toy", "black and white penguin", "black and white nesting doll", "penguin doll",
                "small penguin", "large penguin", "black and white owl", "the smallest penguin",
                "the largest penguin", "black round toy"],
}
KIND_TEST = {"duck": ["yellow duck", "rubber duck"], "doll": ["nesting doll", "matryoshka doll", "red and white doll",
             "gold figurine", "green and gold figurine", "painted wooden doll"],
             "penguin": ["penguin toy", "black and white penguin"]}
LOOK_PROMPTS = {"duck": ["yellow duck", "rubber duck", "toy", "yellow toy", "small yellow duck", "duck"],
                "doll": ["nesting doll", "gold figurine", "the smallest nesting doll", "matryoshka doll", "doll",
                         "green and gold figurine", "red and white doll", "small nesting doll", "figurine", "toy",
                         "painted wooden doll", "green doll"],
                "penguin": ["penguin toy", "black and white nesting doll", "black and white penguin", "doll",
                            "small penguin", "toy", "the smallest penguin", "figurine", "black and white owl", "nesting doll"]}
HEAD_MULTI_PROMPTS = {
    "duck": ["yellow duck", "rubber duck"],
    "doll": ["nesting doll", "matryoshka doll", "red and white doll", "green and gold figurine", "gold figurine"],
    "penguin": ["penguin toy", "black and white penguin", "black and white nesting doll"],
}
TILE_MULTI_PROMPTS = {
    "duck": ["yellow duck", "rubber duck", "small yellow duck"],
    "doll": ["nesting doll", "matryoshka doll", "red and white doll", "green and gold figurine", "gold figurine", "painted wooden doll"],
    "penguin": ["penguin toy", "black and white penguin", "black and white nesting doll", "small penguin"],
}
# straight-down mask areas from LOOK_H[0] of one doll set, relative to the smallest (ducks 1:2.1:3.7:6.0:9.1,
# gold matryoshka 1:2.1:3.7:6.4:10.7, measured by this program's own looks in v3; used scale-free)
AREA_RATIO = [1.0, 2.08, 3.67, 6.2, 9.9]
# absolute SAM3 areas (px, as seen from LOOK_H[0]) per doll set, measured by rounds 2's own looks (v3 / v4 logs):
# ducks; gold matryoshka; green-gold matryoshka (ranks 1, 2 interpolated); the random half's two sets (pooled)
TABLES = {"duck": [[2850, 5950, 10400, 16900, 26300]],
          "doll": [[1300, 2700, 4850, 8300, 13900], [1260, 2500, 4500, 7650, 11600], [2000, 3750, 7050, 10550, 15900]],
          "penguin": [[2000, 3750, 7050, 10550, 15900], [1300, 2700, 4850, 8300, 13900]]}
# oblique look: box height (px at 0.26 m) per rank, measured in probe 1016-192511 (ranks 1-4; rank 0 extrapolated)
OBL_BH = [60.0, 86.0, 118.0, 150.0, 187.0]
# cam_head pinhole solid-angle normalized area ratios (area_px * z_cam^3 / dist at plane_z = TABLE_Z + 0.04)
HEAD_AREA_RATIO = [1.0, 2.05, 3.55, 5.45, 7.20]
OBL_PITCH, OBL_D = 30.0, 0.26
TILES = {"left": [(-0.33, -0.15), (-0.11, -0.15)], "right": [(0.33, -0.15), (0.11, -0.15)]}


def say(*a):
    print(" ".join(str(x) for x in a))


def r3(v):
    return "(" + ",".join("%.3f" % float(c) for c in v) + ")"


def count(r):
    try:
        NA[0] += int(r.steps_used or 0)
    except Exception:
        pass
    return r


# ----------------------------------------------------------------------------- motion helpers
def mv(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, path="line", tag="", quiet=False):
    try:
        r = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=gripper,
                         pitch=pitch, yaw=yaw, roll=roll, path=path)
    except ValueError as e:
        say("  mv", tag, "ValueError", e)
        return None
    count(r)
    if not r.reached and not quiet:
        say("  mv %s %s %s %s d=%.3f%s%s" % (tag, arm, path, r3(xyz), r.dist_to_target_m,
            " ik" if r.ik_error else "", " BLK" if r.blocked else ""))
    return r


def mv_try(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, tag=""):
    """line first, then auto"""
    r = mv(arm, xyz, pitch, yaw, roll, gripper, "line", tag, quiet=True)
    if r is not None and (r.reached or r.steps_used > 0 and r.dist_to_target_m < 0.02):
        return r
    if r is None or r.steps_used == 0:
        r = mv(arm, xyz, pitch, yaw, roll, gripper, "auto", tag + "/a")
    return r


def ok(r, tol=0.02):
    return r is not None and (r.reached or r.dist_to_target_m < tol)


def grip(arm, cmd, opening=None):
    try:
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=opening)
        count(g)
        try:
            if g.step is not None:
                NA[0] = max(NA[0], int(g.step))
            if g.step_limit:
                LIM[0] = int(g.step_limit)
        except Exception:
            pass
        return g
    except Exception as e:
        say("  grip err", e)
        return None


def to_survey(arm):
    xyz, p, y = SURVEY[arm]
    st = robo.state().arm(arm)
    if st.tcp_pos[2] < 0.955:
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], min(1.0, st.tcp_pos[2] + 0.08)], tag="up", quiet=True)
    r = mv(arm, xyz, pitch=p, yaw=y, roll=0.0, path="auto", tag="survey", quiet=True)
    AT_SURVEY[arm] = True
    if not ok(r, 0.03):
        r = mv(arm, [xyz[0], xyz[1], 1.04], pitch=p, yaw=y, roll=0.0, path="auto", tag="survey2")
    if not ok(r, 0.03):
        count(robo.home(arm))
    return r


AT_SURVEY = {"left": False, "right": False}


def retreat(arm):
    """after a placement: rise clear of every doll at the current xy (no survey pose)"""
    st = robo.state().arm(arm)
    if st.tcp_pos[2] < 0.965:
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.97], gripper=robo.OPEN, tag="retreat", quiet=True)
    AT_SURVEY[arm] = False


def use_arm(arm):
    """the other arm goes to its survey pose before this one works (out of its way and of the head view)"""
    other = "right" if arm == "left" else "left"
    if not AT_SURVEY[other]:
        to_survey(other)
    AT_SURVEY[arm] = False


def go_home(arm):
    st = robo.state().arm(arm)
    if st.tcp_pos[2] < 0.95:
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], min(1.0, st.tcp_pos[2] + 0.06)], tag="up", quiet=True)
    for _ in range(3):
        h = count(robo.home(arm))
        if h.reached:
            return True
    return False


# ----------------------------------------------------------------------------- geometry
def cam_mats(cam):
    meta = robo.camera_meta(cam)
    return np.array(meta["intrinsic_matrix"], float), np.array(meta["extrinsic_matrix"], float)


def project(K, Tm, P):
    """world point -> (row, col, depth)"""
    P = np.asarray(P, float)
    pc = (P - Tm[:3, 3]) @ Tm[:3, :3]
    z = -pc[..., 2]
    u = K[0, 2] + K[0, 0] * pc[..., 0] / z
    v = K[1, 2] - K[1, 1] * pc[..., 1] / z
    return v, u, z


def ray_plane(K, Tm, row, col, zp):
    d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
    dw = Tm[:3, :3] @ d
    o = Tm[:3, 3]
    if abs(dw[2]) < 1e-6:
        return None
    s = (zp - o[2]) / dw[2]
    if s <= 0:
        return None
    return o + s * dw


# ----------------------------------------------------------------------------- perception
class Doll:
    def __init__(self, xyz, obs):
        self.x, self.y = float(xyz[0]), float(xyz[1])
        self.obs = [obs]
        self.h = None        # measured height (locate)
        self.L = None
        self.W = None
        self.score = obs.get("score") or 0.0
        self.prompt = obs.get("prompt")
        self.sam = None      # SAM3 mask area seen straight down from LOOK_H[0] (scaled)
        self.blob = None     # colour-blob area, same scale
        self.looked = False
        self.fresh = False
        self.rank = None
        self.slot = None
        self.done = False
        self.src = obs.get("note") or "sweep"
        self.bh = None       # oblique-look mask box height (px at OBL_D)
        self.oarea = None
        self.bh_sc = 0.0
        self.bh_off = 999.0
        self.obl_seen = False
        self.drop_cnt = 0
        self.z_drop_off = 0.0
        self.give_up = False
        self.head_box = None
        self.head_area = None   # v21: distance-normalized cam_head SAM3 area (area_px * dist^2)
        self.dino_sim = None
        self.check_sz = None

    def size3(self):
        h = self.h if self.h else 0.06
        L = self.L if self.L else 0.05
        W = self.W if self.W else 0.04
        return (h * max(L, 0.02) * max(W, 0.02)) ** (1.0 / 3.0)

    def hx(self):
        if self.rank is not None:
            return [0.020, 0.027, 0.034, 0.041, 0.049][self.rank]
        return 0.045

    def hy(self):
        if self.rank is not None:
            return [0.025, 0.034, 0.043, 0.053, 0.063][self.rank]
        return 0.06

    def height(self):
        if self.rank is not None:
            return HEIGHTS[self.rank]
        return self.h if self.h else 0.10

    def __repr__(self):
        return "D[r%s (%.3f,%.3f) sam=%s blob=%s h=%s s=%.2f]" % (self.rank, self.x, self.y,
            int(self.sam) if self.sam else "-", int(self.blob) if self.blob else "-",
            "%.3f" % self.h if self.h else "?", self.score)


def in_zone(xyz):
    return ZONE_X[0] <= xyz[0] <= ZONE_X[1] and ZONE_Y[0] <= xyz[1] <= ZONE_Y[1]


def sight_ok(s):
    if not s.found or s.center_xyz is None:
        return False
    if s.score is not None and s.score < 0.3:
        return False
    if not in_zone(s.center_xyz):
        return False
    if s.height_m is not None and (s.height_m < 0.025 or s.height_m > 0.20):
        return False
    if s.length_m is not None and s.length_m > 0.18:
        return False
    return True


def obs_of(s, prompt, cam):
    return {"xyz": s.center_xyz, "h": s.height_m, "L": s.length_m, "W": s.width_m, "score": s.score,
            "views": s.views, "note": s.note, "prompt": prompt, "cam": cam, "top": s.top_z}


def add_obs(dolls, s, prompt, cam, merge=0.045):
    o = obs_of(s, prompt, cam)
    best, bd = None, 1e9
    for d in dolls:
        dd = math.hypot(d.x - s.center_xyz[0], d.y - s.center_xyz[1])
        if dd < bd:
            best, bd = d, dd
    if best is not None and bd < merge:
        best.obs.append(o)
        good = (o["views"] or 1) >= 2 and not o["note"]
        if good and (o["score"] or 0) > best.score - 0.2:
            best.x, best.y = float(s.center_xyz[0]), float(s.center_xyz[1])
        if (o["score"] or 0) > best.score:
            best.score, best.prompt = o["score"], prompt
        return False
    dolls.append(Doll(s.center_xyz, o))
    return True


def safe_locate(prompt, cam):
    try:
        return robo.locate(prompt, camera=cam)
    except Exception as e:
        say("  locate err", prompt, cam, e)
        return None


def safe_segment(prompt, cam):
    try:
        return robo.segment(prompt, camera=cam)
    except Exception as e:
        say("  segment err", prompt, cam, e)
        return None


def choose_kind():
    best, bk = 0.0, "doll"
    for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        for k, ps in KIND_TEST.items():
            for p in ps:
                s = safe_locate(p, cam)
                sc = (s.score or 0.0) if (s is not None and s.found) else 0.0
                if s is not None and s.found and s.center_xyz is not None and not in_zone(s.center_xyz):
                    sc *= 0.5
                if sc > best:
                    best, bk = sc, k
        if best >= 0.25:
            break
    if best < 0.25:
        bk = "doll"
    say("kind", bk, "%.2f" % best)
    return bk


def saliency_candidates(dolls, kind, want):
    """colour blobs of the head image in the doll zone that no known doll explains"""
    try:
        K, Tm = cam_mats("cam_head")
        img = np.asarray(robo.image("cam_head"))
    except Exception as e:
        say("  saliency err", e)
        return 0
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[:, :, c]), 61) for c in range(3)], 2)
    d = np.sqrt(((lab.astype(np.float32) - bg.astype(np.float32)) ** 2).sum(2))
    H, Wd = d.shape
    rows, cols = np.mgrid[0:H, 0:Wd]
    zone = np.zeros((H, Wd), bool)
    Rm = Tm[:3, :3]
    dirs = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows, dtype=float)], -1)
    dw = dirs @ Rm.T
    o = Tm[:3, 3]
    for zl in (TABLE_Z, TABLE_Z + 0.06):
        s = (zl - o[2]) / dw[..., 2]
        px = o[0] + s * dw[..., 0]
        py = o[1] + s * dw[..., 1]
        zone |= (px > ZONE_X[0]) & (px < ZONE_X[1]) & (py > ZONE_Y[0]) & (py < ZONE_Y[1]) & (s > 0)
    fg = (d > 28) & zone
    for dl in dolls:
        h = dl.height()
        v0, u0, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z])
        v1, u1, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z + h])
        rad = 10 + 260.0 * 0.05 / 0.6
        r0 = int(min(v0, v1) - 12); r1 = int(max(v0, v1) + 12)
        c0 = int(min(u0, u1) - rad); c1 = int(max(u0, u1) + rad)
        fg[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = False
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
    comps = sorted([(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 40], reverse=True)
    added = 0
    tried = 0
    for area, i in comps[:12]:
        if added >= want or tried >= 7:
            break
        tried += 1
        cy, cx = cents[i][1], cents[i][0]
        try:
            sp = robo.back_project(int(round(cy)), int(round(cx)), camera="cam_head")
        except Exception as e:
            say("  bp err", e)
            continue
        say("  blob %dpx (%d,%d) %s %s" % (area, cy, cx, sp.surface, r3(sp.xyz)))
        if sp.surface != "object" or sp.xyz[2] < TABLE_Z + 0.012:
            continue
        if not (BLOB_X[0] <= sp.xyz[0] <= BLOB_X[1] and BLOB_Y[0] <= sp.xyz[1] <= BLOB_Y[1]):
            continue
        far = all(math.hypot(dl.x - sp.xyz[0], dl.y - sp.xyz[1]) > 0.06 for dl in dolls)
        if far:
            o = {"xyz": sp.xyz, "h": None, "L": None, "W": None, "score": 0.3, "views": 1, "note": "blob",
                 "prompt": KINDS[kind][0], "cam": "blob", "top": sp.xyz[2]}
            if not (-0.47 <= sp.xyz[0] <= 0.47 and -0.27 <= sp.xyz[1] + 0.02 <= -0.03):
                say("  blob outside the spawn region")
                continue
            dl = Doll([sp.xyz[0], sp.xyz[1] + 0.02], o)   # the ray meets the doll's front
            dl.h = max(0.04, sp.xyz[2] - TABLE_Z + 0.01)
            dolls.append(dl)
            added += 1
    return added


def sam3_head_sweep(dolls, kind):
    """v20: multi-candidate SAM3 on cam_head (0 motion steps) finds all dolls in one pass without top-1 misses"""
    if not hasattr(robo, "detect_candidates"):
        return 0
    try:
        cands = robo.detect_candidates(
            "cam_head",
            prompts=HEAD_MULTI_PROMPTS[kind],
            plane_z=TABLE_Z + 0.035,
            min_score=0.22,
            workspace_xy=[ZONE_X[0], ZONE_X[1], ZONE_Y[0], ZONE_Y[1]],
            geom_bounds={
                "min_area_px": 40,
                "max_area_px": 20000,
                "min_length_m": 0.014,
                "max_length_m": 0.16,
                "min_width_m": 0.010,
                "max_width_m": 0.15,
                "max_aspect": 3.0,
            },
            exclude_robot=True,
            robot_pad_px=4.0,
            dedup_radius_m=0.04,
            early_stop_on_hit=False,
            max_candidates=12,
            return_masks=False,
        )
    except Exception as e:
        say("  head_mc err", e)
        return 0
    Tm_h = None
    try:
        _, Tm_h = cam_mats("cam_head")
    except Exception:
        Tm_h = None
    added = 0
    for c in cands:
        xy = c.get("xy")
        if not xy or len(xy) < 2:
            continue
        x, y = float(xy[0]), float(xy[1])
        if not in_zone([x, y, TABLE_Z + 0.04]):
            continue
        sc = float(c.get("score") or 0.0)
        bb = c.get("bbox_xyxy")
        apx = float(c.get("area_px") or 0.0)
        h_area = None
        if apx > 0:
            if Tm_h is not None:
                # v23: exact pinhole solid-angle normalization (area_px * z_cam^3 / dist) removes edge |x| distortion
                dp = np.array([x, y, TABLE_Z + 0.04], float) - Tm_h[:3, 3]
                pc = dp @ Tm_h[:3, :3]
                z_cam = float(-pc[2])
                dist_h = float(np.linalg.norm(dp))
                h_area = (apx * (z_cam ** 3) / dist_h) if (z_cam > 0.1 and dist_h > 0.1) else apx
            else:
                h_area = apx
        best, bd = None, 1e9
        for d in dolls:
            dd = math.hypot(d.x - x, d.y - y)
            if dd < bd:
                best, bd = d, dd
        if best is not None and bd < 0.05:
            if bb and best.head_box is None:
                best.head_box = [float(v) for v in bb[:4]]
            if h_area is not None and (best.head_area is None or sc > best.score):
                best.head_area = h_area
            if sc > best.score:
                best.score = sc
                best.prompt = c.get("prompt") or best.prompt
            continue
        o = {
            "xyz": [x, y, TABLE_Z + 0.04],
            "h": None,
            "L": c.get("length_m"),
            "W": c.get("width_m"),
            "score": sc,
            "views": 1,
            "note": "head_mc",
            "prompt": c.get("prompt") or HEAD_MULTI_PROMPTS[kind][0],
            "cam": "cam_head",
            "top": None,
        }
        dl = Doll([x, y, TABLE_Z + 0.04], o)
        dl.src = "head_mc"
        dl.head_area = h_area
        if bb:
            dl.head_box = [float(v) for v in bb[:4]]
        dolls.append(dl)
        added += 1
        say("  head_mc '%s' (%.3f,%.3f) a=%d ha=%.0f sc=%.2f" % (o["prompt"], x, y, int(apx), h_area or 0.0, sc))
    return added


def sweep(kind):
    dolls = []
    n_mc = sam3_head_sweep(dolls, kind)
    # v20: when multi-candidate cam_head already found >=5 dolls, only run a short head locate pass for 3D heights
    if n_mc >= 5:
        cams_prompts = [("cam_head", KINDS[kind][:4])]
    else:
        cams_prompts = [(cam, KINDS[kind]) for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist")]
    for cam, ps in cams_prompts:
        for p in ps:
            s = safe_locate(p, cam)
            if s is not None and sight_ok(s):
                new = add_obs(dolls, s, p, cam)
                if new:
                    say("  new %s '%s' %s h=%.3f sc=%.2f v=%d" % (cam[4:], p, r3(s.center_xyz), s.height_m or 0,
                        s.score or 0, s.views))
        if len(dolls) >= 8:
            break
    for d in dolls:
        good = [o for o in d.obs if (o["views"] or 1) >= 2 and not o["note"] and o["h"]]
        src = good if good else [o for o in d.obs if o["h"]]
        if src:
            d.h = float(np.median([o["h"] for o in src]))
            d.L = float(np.median([o["L"] for o in src if o["L"]] or [0.05]))
            d.W = float(np.median([o["W"] for o in src if o["W"]] or [0.04]))
    return dolls


FINGER_ROWS = 225


def blob_at(img, rc, cr, cam=None):
    """area / centroid of the not-table-coloured blob at pixel rc in a straight-down wrist image"""
    im = cv2.GaussianBlur(np.ascontiguousarray(img), (7, 7), 0)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    H, W = lab.shape[:2]
    excl = np.zeros((H, W), bool)
    excl[FINGER_ROWS:, :175] = True
    excl[FINGER_ROWS:, 465:] = True
    if cam is not None and hasattr(robo, "robot_mask"):
        try:
            rm = np.asarray(robo.robot_mask(cam, pad_px=4.0, scale=0.88, between=True), dtype=bool)
            if rm.shape == (H, W):
                excl |= rm
        except Exception:
            pass
    band = np.zeros((H, W), bool)
    band[:45, :] = True
    band[:, :45] = True
    band[:, W - 45:] = True
    band[H - 45:, :] = True
    band &= ~excl
    ref = np.median(lab[band], axis=0)
    d = np.sqrt(((lab - ref) ** 2 * np.array([0.35, 1.0, 1.0], np.float32)).sum(2))
    spread = float(np.percentile(d[band], 75))
    thr = max(14.0, 2.5 * spread)
    fg = ((d > thr) & ~excl).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
    r0, c0 = int(round(rc[0])), int(round(rc[1]))
    best = None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < 300:
            continue
        cy, cx = cents[i][1], cents[i][0]
        dist = math.hypot(cy - r0, cx - c0)
        inside = 0 <= r0 < H and 0 <= c0 < W and lbl[r0, c0] == i
        if not inside and dist > cr:
            continue
        q = (0 if inside else 1, dist)
        if best is None or q < best[0]:
            best = (q, a, (cy, cx), stats[i])
    if best is None:
        return None
    st = best[3]
    touches = st[cv2.CC_STAT_LEFT] <= 1 or st[cv2.CC_STAT_TOP] <= 1 or \
        st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH] >= W - 1 or st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT] >= H - 1
    return {"area": float(best[1]), "c": best[2], "w": int(st[cv2.CC_STAT_WIDTH]), "h": int(st[cv2.CC_STAT_HEIGHT]),
            "edge": bool(touches), "thr": thr}


def look(d, kind, arm, keep_area=False):
    """straight-down wrist look at d from a fixed camera height; area + position"""
    cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
    st = robo.state().arm(arm)
    if st.gripper > 0.88 or st.gripper < 0.80:
        grip(arm, robo.OPEN, opening=0.85)    # an opening < 0.9 makes the pose exact (no half turn)
    hc_used, r = None, None
    for hc in LOOK_H:
        r = mv_try(arm, [d.x, d.y - CAM_AHEAD, TABLE_Z + hc - CAM_UP], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="look")
        if ok(r, 0.015):
            hc_used = hc
            break
    if hc_used is None:
        say("  look: no pose for", d)
        return False
    try:
        K, Tm = cam_mats(cam)
        img = np.asarray(robo.image(cam))
    except Exception as e:
        say("  look err", e)
        return False
    cam_z = Tm[2, 3]
    hg = d.height() if d.rank is not None else 0.08
    exp = project(K, Tm, [d.x, d.y, TABLE_Z + 0.5 * hg])
    k = ((LOOK_H[0] - 0.04) / max(0.05, cam_z - TABLE_Z - 0.04)) ** 2   # area as if seen from LOOK_H[0]
    sam = None
    prompts = [d.prompt] + [p for p in LOOK_PROMPTS[kind] if p != d.prompt]
    for p in prompts[:10]:
        s = safe_segment(p, cam)
        if s is None or not s.found or s.centroid is None:
            continue
        off = math.hypot(s.centroid[0] - exp[0], s.centroid[1] - exp[1])
        if off < 75 and s.area_px > 600 and (s.score or 0) > 0.25:
            sam = (s.area_px, s.centroid, s.score, p, off)
            break
    b = blob_at(img, (exp[0], exp[1]), 75, cam=cam)
    # position from the mask centroid (camera nearly straight above: the height assumed hardly matters)
    src = None
    lim = 0.07
    used = False
    if sam is not None:
        src = sam[1]
    elif b is not None and not b["edge"] and blob_plausible(b["area"] * k, d, kind):
        src = b["c"]
        if d.rank is not None:
            lim = 0.02      # v18: blob-only corrections of a known doll stay small (merged blobs moved it 3-5 cm)
    if src is not None:
        P = ray_plane(K, Tm, src[0], src[1], TABLE_Z + 0.5 * hg)
        if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < lim:
            d.x, d.y = float(P[0]), float(P[1])
            d.fresh = True
            used = True
    d.check_sz = (sam[0] * k) if sam is not None else ((b["area"] * k) if (b is not None and not b["edge"]) else None)
    if not keep_area:
        d.sam = sam[0] * k if sam is not None else None
        d.blob = b["area"] * k if (b is not None and not b["edge"]) else None
        if sam is not None:
            d.prompt = sam[3]
        d.looked = True
    say("  look %s hc=%.2f sam=%s blob=%s -> (%.3f,%.3f)" % (arm[0], hc_used,
        "%d/%.2f/%dpx'%s'" % (sam[0], sam[2], sam[4], sam[3]) if sam else "-",
        "%d%s" % (b["area"], "E" if b["edge"] else "") if b else "-", d.x, d.y))
    if keep_area:
        return used
    return sam is not None or (b is not None and not b["edge"])


def blob_plausible(a, d, kind):
    """a straight-down blob area (scaled to LOOK_H[0]) that the doll could have"""
    if d.rank is None:
        return area_ok(a, kind)
    lo = 0.45 * min(t[d.rank] for t in TABLES[kind])
    hi = 1.6 * max(t[d.rank] for t in TABLES[kind])
    return lo <= a <= hi


def tile_search(dolls, kind, arm):
    """straight-down wrist views of the spawn region from the fixed look height; SAM3 masks far from every known
    candidate become new candidates (segment returns only its best mask, so several prompts per view)"""
    cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
    st = robo.state().arm(arm)
    if st.gripper > 0.88 or st.gripper < 0.80:
        grip(arm, robo.OPEN, opening=0.85)
    added = []
    prompts = LOOK_PROMPTS[kind] + ["the smallest " + kind if kind != "doll" else "the smallest doll", "tiny " + kind]
    for tx, ty in TILES[arm]:
        r = None
        for hc in (LOOK_H[0], 0.32, 0.26):
            r = mv_try(arm, [tx, ty - CAM_AHEAD, TABLE_Z + hc - CAM_UP], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="tile")
            if ok(r, 0.02):
                break
        if not ok(r, 0.02):
            say("  tile %s (%.2f,%.2f): no pose" % (arm[0], tx, ty))
            continue
        try:
            K, Tm = cam_mats(cam)
        except Exception as e:
            say("  tile err", e)
            continue
        k_area = ((LOOK_H[0] - 0.04) / max(0.05, Tm[2, 3] - TABLE_Z - 0.04)) ** 2
        if hasattr(robo, "detect_candidates"):
            try:
                mc_cands = robo.detect_candidates(
                    cam,
                    prompts=TILE_MULTI_PROMPTS[kind],
                    plane_z=TABLE_Z + 0.035,
                    min_score=0.28,
                    workspace_xy=[ZONE_X[0], ZONE_X[1], ZONE_Y[0], ZONE_Y[1]],
                    geom_bounds={
                        "min_area_px": 600,
                        "max_area_px": 36000,
                        "min_length_m": 0.018,
                        "max_length_m": 0.16,
                        "min_width_m": 0.014,
                        "max_width_m": 0.15,
                        "max_aspect": 2.8,
                    },
                    exclude_robot=True,
                    robot_pad_px=4.0,
                    dedup_radius_m=0.04,
                    early_stop_on_hit=False,
                    max_candidates=8,
                    return_masks=False,
                )
            except Exception as e:
                say("  tile_mc err", e)
                mc_cands = []
            for c in mc_cands:
                xy = c.get("xy")
                if not xy or len(xy) < 2:
                    continue
                P = [float(xy[0]), float(xy[1]), TABLE_Z + 0.035]
                if not in_zone(P):
                    continue
                apx = float(c.get("area_px") or 0)
                if not area_ok(apx * k_area, kind):
                    continue
                if any(math.hypot(o.x - P[0], o.y - P[1]) < 0.048 for o in dolls + added):
                    continue
                p_used = c.get("prompt") or TILE_MULTI_PROMPTS[kind][0]
                sc_val = float(c.get("score") or 0.4)
                o = {"xyz": P, "h": None, "L": c.get("length_m"), "W": c.get("width_m"), "score": sc_val,
                     "views": 1, "note": "tile_mc", "prompt": p_used, "cam": cam, "top": None}
                dl = Doll(P, o)
                dl.src = "tile_mc"
                added.append(dl)
                say("  tile_mc %s new '%s' (%.3f,%.3f) a=%d sc=%.2f" % (arm[0], p_used, P[0], P[1], apx * k_area, sc_val))
        if len(dolls) + len(added) >= 6:
            continue
        for p in prompts:
            sg = safe_segment(p, cam)
            if sg is None or not sg.found or sg.centroid is None or (sg.score or 0) < 0.3:
                continue
            if sg.centroid[0] > FINGER_ROWS and (sg.centroid[1] < 175 or sg.centroid[1] > 465):
                continue
            P = ray_plane(K, Tm, sg.centroid[0], sg.centroid[1], TABLE_Z + 0.035)
            if P is None or not in_zone(P):
                continue
            if not area_ok(sg.area_px * k_area, kind):
                continue
            if any(math.hypot(o.x - P[0], o.y - P[1]) < 0.05 for o in dolls + added):
                continue
            o = {"xyz": P, "h": None, "L": None, "W": None, "score": float(sg.score or 0.4), "views": 1, "note": "tile",
                 "prompt": p, "cam": cam, "top": None}
            dl = Doll(P, o)
            dl.src = "tile_generic" if p in ("toy", "doll", "figurine") else "tile"
            added.append(dl)
            say("  tile %s new '%s' (%.3f,%.3f) a=%d sc=%.2f" % (arm[0], p, P[0], P[1], sg.area_px * k_area, sg.score or 0))
    return added


def oblique(d, kind, arm, refine=False):
    """look at d from the front-above (camera 60 deg down, OBL_D from its middle): box height of a centred mask"""
    cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
    hg = d.height() if d.rank is not None else 0.08
    M = np.array([d.x, d.y, TABLE_Z + 0.5 * hg])
    cp = math.radians(OBL_PITCH + 30.0)
    C = M - OBL_D * np.array([0.0, math.cos(cp), -math.sin(cp)])
    pr = math.radians(OBL_PITCH)
    off = -0.0601 * np.array([0, math.cos(pr), -math.sin(pr)]) + 0.0509 * np.array([0, math.sin(pr), math.cos(pr)])
    tcp = C - off
    r = mv_try(arm, list(tcp), pitch=OBL_PITCH, yaw=0.0, roll=0.0, tag="obl")
    gp_used = OBL_PITCH
    if not ok(r, 0.02):
        r = None
        for gp, D in ((42.0, 0.24), (50.0, 0.22)):
            cp2 = math.radians(gp + 30.0)
            C2 = M - D * np.array([0.0, math.cos(cp2), -math.sin(cp2)])
            pr2 = math.radians(gp)
            off2 = -0.0601 * np.array([0, math.cos(pr2), -math.sin(pr2)]) + 0.0509 * np.array([0, math.sin(pr2), math.cos(pr2)])
            r = mv_try(arm, list(C2 - off2), pitch=gp, yaw=0.0, roll=0.0, tag="obl2")
            if ok(r, 0.02):
                gp_used = gp
                break
        if not ok(r, 0.02):
            say("  obl: no pose", r3(tcp))
            return False
    try:
        K, Tm = cam_mats(cam)
    except Exception as e:
        say("  obl err", e)
        return False
    exp = project(K, Tm, M)
    dist = float(np.linalg.norm(M - Tm[:3, 3]))
    hit = None
    for p in ([d.prompt] + [q for q in KINDS[kind] if q != d.prompt])[:8]:
        sg = safe_segment(p, cam)
        if sg is None or not sg.found or sg.centroid is None or (sg.score or 0) < 0.5 or sg.box is None:
            continue
        o = math.hypot(sg.centroid[0] - exp[0], sg.centroid[1] - exp[1])
        if o > 60:
            continue
        try:
            bh = float(sg.box[3] - sg.box[1]) * dist / OBL_D
        except Exception:
            continue
        hit = (bh, sg.area_px * (dist / OBL_D) ** 2, sg.score, o, sg.centroid, p)
        break
    if hit is None:
        say("  obl (%.3f,%.3f): no centred mask" % (d.x, d.y))
        return False
    if gp_used == OBL_PITCH:
        d.bh, d.oarea = hit[0], hit[1]
        d.bh_sc, d.bh_off = float(hit[2] or 0.0), float(hit[3])
    elif (hit[2] or 0) >= 0.70 and 35 < hit[0] < 230:
        d.obl_seen = True
    if not d.fresh or refine:
        h_est = d.height() if d.rank is not None else min(0.14, max(0.045, hit[0] / 1350.0))
        P = ray_plane(K, Tm, hit[4][0], hit[4][1], TABLE_Z + 0.5 * h_est)
        if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < 0.05:
            d.x, d.y = float(P[0]), float(P[1])
            d.fresh = True
    say("  obl%s (%.3f,%.3f) bh=%.0f a=%d sc=%.2f off=%dpx '%s'" % ("" if gp_used == OBL_PITCH else "@%d" % gp_used, d.x, d.y, hit[0], hit[1], hit[2] or 0, hit[3], hit[5]))
    return True


def fit_table(vals, tab, sig=0.06, sprior=0.10):
    import itertools
    lv = [math.log(v) for v in vals]
    best = None
    for sub in itertools.combinations(range(5), len(vals)):
        lr = [math.log(tab[k]) for k in sub]
        c = sum(a - b for a, b in zip(lv, lr)) / (len(lv) + (sig / sprior) ** 2)
        res = sum((a - b - c) ** 2 for a, b in zip(lv, lr)) / sig ** 2 + (c / sprior) ** 2
        if best is None or res < best[0]:
            best = (res, sub, c)
    return best


# ----------------------------------------------------------------------------- ranking
def fit_ranks(vals, kind):
    """vals: areas (sorted ascending) of some dolls; the increasing ranks that best fit one of the kind's
    absolute area tables (one free scale factor with a prior of ~12%)"""
    import itertools
    lv = [math.log(v) for v in vals]
    best = None
    for ti, tab in enumerate(TABLES[kind]):
        for sub in itertools.combinations(range(5), len(vals)):
            lr = [math.log(tab[k]) for k in sub]
            n = len(lv)
            c = sum(a - b for a, b in zip(lv, lr)) / (n + (0.05 / 0.12) ** 2)   # shrunk scale
            res = sum((a - b - c) ** 2 for a, b in zip(lv, lr)) / 0.05 ** 2 + (c / 0.12) ** 2
            if best is None or res < best[0]:
                best = (res, sub, c, ti)
    return best


def area_ok(a, kind):
    """a straight-down SAM3 area that some doll of the kind could have"""
    lo = min(t[0] for t in TABLES[kind]) * 0.55
    hi = max(t[4] for t in TABLES[kind]) * 1.45
    return lo <= a <= hi


def rank_dolls(dolls, kind):
    n = len(dolls)
    if n != 5:
        order = sorted(dolls, key=lambda d: d.sam or (d.head_area or 0) or (d.blob or 0) or d.size3() * 1e5)
        for k, d in enumerate(order):
            d.rank = k
        say("rank (n=%d) by area/size" % n)
        return order
    obl = sorted([d for d in dolls if d.bh and 45 < d.bh < 215], key=lambda d: d.bh)
    has_ha = [d for d in dolls if d.head_area and d.head_area > 0]
    if kind != "duck" and (len(obl) >= 1 or len(has_ha) >= 3):
        # v21: unified multi-cue joint assignment across oblique bh (weighted by mask quality),
        # straight-down SAM3 area, distance-normalized cam_head SAM3 area (head_area), and fallback 3D height.
        import itertools
        def cst_single(d, k, c):
            tot_d = 0.0
            used_vis = False
            if d.bh and 45 < d.bh < 215:
                clean = (d.bh_off <= 35.0 and d.bh_sc >= 0.70)
                sig = 0.08 if clean else 0.32
                tot_d += (math.log(d.bh / OBL_BH[k]) - c) ** 2 / (sig ** 2)
                used_vis = True
            if d.sam and area_ok(d.sam, kind):
                tot_d += min((math.log(d.sam / t[k])) ** 2 for t in TABLES[kind]) / (0.16 ** 2)
                used_vis = True
            if not used_vis and not (d.head_area and d.head_area > 0) and d.h:
                tot_d += (math.log(max(0.02, d.h) / HEIGHTS[k])) ** 2 / (0.45 ** 2)
            return tot_d
        c_grid = (-0.06, -0.03, 0.0, 0.03, 0.06) if obl else (0.0,)
        bestp = None
        for perm in itertools.permutations(range(5)):
            ha_pairs = [(d.head_area, HEAD_AREA_RATIO[k]) for d, k in zip(dolls, perm) if d.head_area and d.head_area > 0]
            ha_cost = 0.0
            if len(ha_pairs) >= 2:
                c_ha = sum(math.log(a / r) for a, r in ha_pairs) / len(ha_pairs)
                ha_cost = sum((math.log(a / r) - c_ha) ** 2 for a, r in ha_pairs) / (0.22 ** 2)
            for c in c_grid:
                tot = ha_cost + sum(cst_single(d, k, c) for d, k in zip(dolls, perm)) + (c / 0.05) ** 2
                if bestp is None or tot < bestp[0]:
                    bestp = (tot, perm, c)
        for d, k in zip(dolls, bestp[1]):
            d.rank = k
        say("rank jointly (cost %.1f, scale %.2f): %s" % (bestp[0], bestp[2], [(int(d.bh) if d.bh else None,
            int(d.sam) if d.sam else None, int(d.head_area) if d.head_area else None, d.rank) for d in dolls]))
        return sorted(dolls, key=lambda d: d.rank)
    meas = sorted([d for d in dolls if d.sam], key=lambda d: d.sam)
    # blob areas count as measurements only where they agree with SAM3 on the dolls that have both
    both = [d for d in dolls if d.sam and d.blob]
    rb = None
    if len(both) >= 2:
        rs = [d.sam / d.blob for d in both]
        med = float(np.median(rs))
        if all(abs(math.log(r / med)) < 0.2 for r in rs):
            rb = med
    extra = [d for d in dolls if not d.sam and d.blob and rb is not None and kind == "duck"]
    area = {id(d): d.sam for d in meas}
    for d in extra:
        area[id(d)] = d.blob * rb
    meas = sorted([d for d in dolls if id(d) in area], key=lambda d: area[id(d)])
    rest = sorted([d for d in dolls if id(d) not in area], key=lambda d: d.head_area if d.head_area else d.size3() * 1e5)
    if len(meas) == 5:
        ranks = [0, 1, 2, 3, 4]
        mode = "area"
    elif meas:
        fr = fit_ranks([area[id(d)] for d in meas], kind)
        ranks = list(fr[1])
        mode = "fit%.1f/t%d" % (fr[0], fr[3])
    else:
        ranks = []
        mode = "size3"
    for d, k in zip(meas, ranks):
        d.rank = k
    free = [k for k in range(5) if k not in ranks]
    for d, k in zip(rest, free):
        d.rank = k
    say("rank by %s (blob x%s): %s | rest %s" % (mode, "%.2f" % rb if rb else "-",
        [(int(area[id(d)]), d.rank) for d in meas], [(round(d.size3(), 3), d.rank) for d in rest]))
    return sorted(dolls, key=lambda d: d.rank)


# ----------------------------------------------------------------------------- planning
def rect_clear(ax, ay, ahx, ahy, bx, by, bhx, bhy, m):
    return abs(ax - bx) >= ahx + bhx + m or abs(ay - by) >= ahy + bhy + m


def slot_blockers(d, dolls, X, Y, m=0.02):
    """dolls in the way of putting d at (X, Y): footprints too close, or (for dolls not yet in their slots)
    too little room along x for the open fingers that will pick them later"""
    out = []
    for o in dolls:
        if o is d:
            continue
        mx = m if o.done else 0.045
        if abs(X - o.x) < max(d.hx(), 0.058) + o.hx() + mx and abs(Y - o.y) < d.hy() + o.hy() + m:
            out.append(o)
    return out


def direct_ok(d, X):
    return (d.x <= REACH["left"][1] and X <= REACH["left"][1]) or (d.x >= REACH["right"][0] and X >= REACH["right"][0])


def sim_moves(dolls, XS, Y):
    """half-moves the run_moves loop would need for this row (direct 1, hand-over 2, park 1), on the current estimates"""
    saved = [(d.x, d.y, d.done, d.slot) for d in dolls]
    for d in dolls:
        d.slot = (XS[d.rank], Y)
        d.done = math.hypot(d.x - d.slot[0], d.y - d.slot[1]) < 0.012
    half, ho, parks, guard = 0, 0, 0, 0
    parked = set()
    while guard < 16:
        guard += 1
        pend = [d for d in dolls if not d.done]
        if not pend:
            break
        free = [d for d in pend if not slot_blockers(d, dolls, d.slot[0], d.slot[1])]
        if free:
            d = min(free, key=lambda d: (not direct_ok(d, d.slot[0]), abs(d.x - d.slot[0]) + abs(d.y - d.slot[1])))
            if direct_ok(d, d.slot[0]):
                half += 1
            else:
                half += 2
                ho += 1
            d.x, d.y = d.slot
            d.done = True
            continue
        blk = None
        for d in pend:
            for o in slot_blockers(d, dolls, d.slot[0], d.slot[1]):
                if not o.done or o in pend:
                    blk = o
                    break
            if blk:
                break
        if blk is None or id(blk) in parked:
            half += 9
            break
        parked.add(id(blk))
        half += 1
        parks += 1
        blk.x, blk.y = (0.47 if blk.x > 0 else -0.47), -0.02
    for d, sv in zip(dolls, saved):
        d.x, d.y, d.done, d.slot = sv
    return half, ho, parks


# finger-rule gaps between neighbouring ranks (slot_blockers' rule for placed neighbours) + an extra margin
_HXR = [0.020, 0.027, 0.034, 0.041, 0.049]


def row_offsets(extra):
    offs = [0.0]
    for k in range(4):
        g = max(max(_HXR[k], 0.058) + _HXR[k + 1], max(_HXR[k + 1], 0.058) + _HXR[k]) + 0.02 + extra
        offs.append(offs[-1] + g)
    return [o - offs[2] for o in offs]


def plan_row(dolls):
    """v18: the row (gap margin, y, x shift) that needs the fewest simulated half-moves; ties -> wider gaps, row nearer
    y -0.16 and x 0"""
    best = None
    use_cl = 0 < len(CLUTTER) < CLUTTER_MAX
    for extra in (0.05, 0.04, 0.03):
        offs = row_offsets(extra)
        for Y in np.arange(-0.21, -0.105, 0.01):
            for X0 in np.arange(-0.24, 0.2401, 0.02):
                XS = [float(X0 + o) for o in offs]
                if XS[0] < -0.42 or XS[4] > 0.42:
                    continue
                half, ho, parks = sim_moves(dolls, XS, float(Y))
                cost = half + abs(Y + 0.16) * 2 - 8.0 * extra + 0.3 * abs(X0)
                if use_cl:
                    for d in dolls:
                        if clutter_gap(XS[d.rank], Y, d.hx(), d.hy()) < 0.005:
                            cost += 1.5
                if best is None or cost < best[0]:
                    best = (cost, float(Y), XS, half, ho, parks, extra)
    say("row plan: %d half-moves (%d hand-overs, %d parks), gap margin %.2f" % (best[3], best[4], best[5], best[6]))
    return best[:3]


# highest grasp point the right arm reaches pointing 60 deg down (yaw 0), from the library's arm model
# (robot constant; round 1's tools/reach2.py); the left arm is the mirror image
_ZX = [-0.22, -0.18, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45]
_ZY = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0]
_ZT = [[0.78, 0.88, 0.92, 1.00, 1.04, 1.04, 1.06, 1.06, 1.04],
       [0.70, 0.86, 0.92, 1.00, 1.06, 1.08, 1.10, 1.10, 1.08],
       [0.70, 0.86, 0.90, 1.00, 1.06, 1.08, 1.10, 1.10, 1.08],
       [0.70, 0.82, 0.88, 1.00, 1.06, 1.10, 1.12, 1.12, 1.10],
       [0.70, 0.78, 0.84, 0.98, 1.04, 1.08, 1.10, 1.10, 1.08],
       [0.70, 0.70, 0.78, 0.94, 1.02, 1.06, 1.08, 1.08, 1.06],
       [0.70, 0.70, 0.78, 0.88, 0.98, 1.04, 1.06, 1.06, 1.04]]


def zcap(arm, x, y):
    x = -x if arm == "left" else x
    if x < _ZX[0] - 0.01:
        return 0.70
    x = min(max(x, _ZX[0]), _ZX[-1])
    y = min(max(y, _ZY[0]), _ZY[-1])
    i = max(0, min(len(_ZX) - 2, int(np.searchsorted(_ZX, x) - 1)))
    j = max(0, min(len(_ZY) - 2, int(np.searchsorted(_ZY, y) - 1)))
    tx = (x - _ZX[i]) / (_ZX[i + 1] - _ZX[i])
    ty = (y - _ZY[j]) / (_ZY[j + 1] - _ZY[j])
    a = _ZT[j][i] * (1 - tx) + _ZT[j][i + 1] * tx
    b = _ZT[j + 1][i] * (1 - tx) + _ZT[j + 1][i + 1] * tx
    return a * (1 - ty) + b * ty


def zcap_path(arm, x0, y0, x1, y1):
    return min(zcap(arm, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in (0.0, 0.25, 0.5, 0.75, 1.0))


def approach_z(d):
    rel, _ = grasp_geom(d)
    return max(TABLE_Z + rel + 0.05, TABLE_Z + d.height() + 0.03)


def can(arm, x, y, d):
    """the arm can come down on d at (x, y) (approach height within the reach table)"""
    if not (-0.31 <= y <= 0.0):
        return False
    return zcap(arm, x, y) >= approach_z(d) + 0.005


def arms_for(d, x0, y0, x1, y1):
    return [a for a in ("left", "right") if can(a, x0, y0, d) and can(a, x1, y1, d)]


def good_arms(d, X, Y, dolls):
    """arms that can move d to (X, Y) carrying it high enough over the dolls near the path"""
    out = []
    rel, _ = grasp_geom(d)
    for a in arms_for(d, d.x, d.y, X, Y):
        zc, need = carry_height(d, rel, d.x, d.y, X, Y, dolls)
        if zc <= zcap_path(a, d.x, d.y, X, Y) - 0.02:
            out.append(a)
    return out


CLUTTER = []
CLUTTER_MAX = 240  # v22: 20 real clutter objects span ~30-180 cells; only disable on noisy patterned tables (>=240/918)


def build_clutter(dolls):
    """grid cells (2 cm) of the table whose head-image pixels are not table-coloured, away from the dolls"""
    del CLUTTER[:]
    try:
        K, Tm = cam_mats("cam_head")
        img = np.asarray(robo.image("cam_head"))
    except Exception as e:
        say("  clutter err", e)
        return
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[:, :, c]), 61) for c in range(3)], 2)
    dd = np.sqrt(((lab.astype(np.float32) - bg.astype(np.float32)) ** 2).sum(2))
    fg = (dd > 28).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if hasattr(robo, "robot_mask"):
        try:
            rm = robo.robot_mask("cam_head")
            if rm is not None and rm.shape[:2] == fg.shape[:2]:
                fg[rm > 0] = 0
        except Exception:
            pass
    for dl in dolls:
        h = dl.height()
        v0, u0, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z])
        v1, u1, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z + h])
        r0 = int(min(v0, v1) - 14); r1 = int(max(v0, v1) + 14)
        c0 = int(min(u0, u1) - 32); c1 = int(max(u0, u1) + 32)
        fg[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = 0
    H, W = fg.shape
    for x in np.arange(-0.50, 0.501, 0.02):
        for y in np.arange(-0.32, 0.021, 0.02):
            v, u, _ = project(K, Tm, [x, y, TABLE_Z])
            r, c = int(round(float(v))), int(round(float(u)))
            if 2 <= r < H - 2 and 2 <= c < W - 2 and fg[r - 2:r + 3, c - 2:c + 3].mean() > 0.4:
                CLUTTER.append((float(x), float(y)))
    say("clutter cells:", len(CLUTTER), sorted(set((round(x, 1), round(y, 1)) for x, y in CLUTTER))[:30])


def clutter_gap(x, y, rx, ry):
    """clearance of a footprint (half extents rx, ry) from the nearest clutter cell (< 0 = overlap)"""
    c = 1.0
    for cx, cy in CLUTTER:
        c = min(c, max(abs(x - cx) - rx - 0.01, abs(y - cy) - ry - 0.01))
    return c


def carry_height(d, z_grip_rel, x0, y0, x1, y1, dolls):
    """grasp-point height that lets the held doll clear every doll near the path"""
    need = 0.0
    for o in dolls:
        if o is d:
            continue
        px, py = x1 - x0, y1 - y0
        L2 = px * px + py * py
        t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((o.x - x0) * px + (o.y - y0) * py) / L2))
        cx, cy = x0 + t * px, y0 + t * py
        dist = math.hypot(o.x - cx, o.y - cy)
        if dist < max(d.hy(), 0.06) + o.hy() + 0.03:
            need = max(need, o.height())
    z = TABLE_Z + z_grip_rel + need + 0.03
    return max(z, TABLE_Z + z_grip_rel + 0.04), need


def free_spot(dolls, d, xs, ys, row_Y, XS, avoid_slots=True):
    hx_eff = max(d.hx(), 0.058)  # v22: open gripper finger half-width along x
    use_cl = 0 < len(CLUTTER) < CLUTTER_MAX
    best = None
    for x in xs:
        for y in ys:
            c = 1e9
            for o in dolls:
                if o is d:
                    continue
                dx = abs(x - o.x) - (hx_eff + o.hx())
                dy = abs(y - o.y) - (d.hy() + o.hy())
                c = min(c, max(dx, dy))
            if use_cl:
                c = min(c, clutter_gap(x, y, d.hx(), d.hy()) + 0.005)
            if avoid_slots:
                for X in XS:
                    dx = abs(x - X) - (hx_eff + 0.05)
                    dy = abs(y - row_Y) - (d.hy() + 0.06)
                    c = min(c, max(dx, dy))
            if best is None or c > best[0]:
                best = (c, x, y)
    return best



# ----------------------------------------------------------------------------- carry path planning (v15)
# v13 carried a doll straight across the table at the height the arm could reach; when that was lower than the
# dolls on the way (13 of 18 failed standard episodes in two runs), the held doll knocked a standing one over.
# Now: a 2 cm grid over the table; a cell is free at carry height zc when the arm reaches zc there and every doll
# whose body is within reach of the held doll's body is low enough to pass over at zc; Dijkstra finds the
# shortest path through free cells (cells that are not free cost 40 times their length), for a few carry heights.
def body_r(o):
    if o.rank is None:
        return 0.05
    if KIND[0] == "doll":
        return [0.016, 0.022, 0.027, 0.033, 0.039][o.rank]
    return o.hy()


GX = [round(-0.52 + 0.02 * i, 3) for i in range(53)]
GY = [round(-0.30 + 0.02 * j, 3) for j in range(16)]


def plan_carry(d, arm, rel, x0, y0, x1, y1, dolls, z_limit=None):
    """-> (waypoints [(x, y)], zc, bad length) for carrying d from (x0, y0) to (x1, y1)"""
    others = [o for o in dolls if o is not d]
    rd = body_r(d)
    # v22: 2-cylinder obstacle clearance:
    #   (1) held doll body (radius rd, bottom at zc - rel) clears o by 3 cm -> zc >= TABLE_Z + rel + o.h + 0.03
    #   (2) gripper/wrist (radius >= 0.058, bottom at zc - 0.02) clears o by 3 cm -> zc >= TABLE_Z + o.h + 0.05
    # This stops small dolls (r0/r1) carried low from clipping tall dolls with the gripper without forcing tall dolls
    # (r3/r4, whose gripper is already above neighbors) unnecessarily into the arm IK ceiling.
    rd_grip = max(rd, 0.058)
    rd_cl = max(rd, 0.045)
    nx, ny = len(GX), len(GY)
    zmax = np.zeros((nx, ny))
    zreq = np.full((nx, ny), TABLE_Z + rel + 0.04)
    use_cl = 0 < len(CLUTTER) < CLUTTER_MAX
    for i, x in enumerate(GX):
        for j, y in enumerate(GY):
            zmax[i, j] = zcap(arm, x, y) - 0.025
            zr = TABLE_Z + rel + 0.04
            for o in others:
                dist = math.hypot(x - o.x, y - o.y)
                bo = body_r(o)
                oh = o.height()
                if dist < rd + bo + 0.025:
                    zr = max(zr, TABLE_Z + rel + oh + 0.03)
                elif dist < rd_grip + bo + 0.025:
                    zr = max(zr, TABLE_Z + oh + 0.05)
            if use_cl:
                for cx, cy in CLUTTER:
                    dx, dy = abs(x - cx), abs(y - cy)
                    if dx < rd + 0.02 and dy < rd + 0.02:
                        zr = max(zr, TABLE_Z + rel + 0.10)
                    elif dx < rd_cl + 0.015 and dy < rd_cl + 0.015:
                        zr = max(zr, TABLE_Z + 0.12)
            zreq[i, j] = zr
    if z_limit is not None:
        zmax = np.minimum(zmax, float(z_limit))

    def cell(x, y):
        i = int(round((x - GX[0]) / 0.02)); j = int(round((y - GY[0]) / 0.02))
        return min(max(i, 0), nx - 1), min(max(j, 0), ny - 1)

    s0, s1 = cell(x0, y0), cell(x1, y1)
    # v18: the lowest level whose path clears every known doll (v16 took the highest reachable one: ~10 native
    # actions more lifting and lowering per carry); never below 7 cm (10 cm on noisy/unmapped tables) under the doll
    floor = TABLE_Z + rel + (0.07 if len(CLUTTER) < CLUTTER_MAX else 0.10)
    zfull = float(max(zreq[s0], zreq[s1], floor))
    ztopr = float(min(zmax[s0], zmax[s1]))
    levels = sorted(set([round(float(v), 3) for v in np.arange(zfull, ztopr + 0.0001, 0.02)] + [round(ztopr, 3)]))
    if levels[0] > ztopr + 1e-6:
        levels = [round(ztopr, 3)]
    zlow = levels[0]
    best = None
    for zc in levels:
        bad = (zreq > zc + 1e-6) | (zmax < zc - 1e-6)
        dist = np.full((nx, ny), 1e9)
        prev = {}
        dist[s0] = 0.0
        pq = [(0.0, s0)]
        while pq:
            dv, c = heapq.heappop(pq)
            if dv > dist[c] + 1e-12:
                continue
            if c == s1:
                break
            i, j = c
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    a, b = i + di, j + dj
                    if not (0 <= a < nx and 0 <= b < ny):
                        continue
                    L = 0.02 * math.hypot(di, dj)
                    w = L * (41.0 if bad[a, b] else 1.0)
                    if dv + w < dist[a, b] - 1e-12:
                        dist[a, b] = dv + w
                        prev[(a, b)] = c
                        heapq.heappush(pq, (dv + w, (a, b)))
        if dist[s1] >= 1e8:
            continue
        cells = [s1]
        while cells[-1] != s0:
            cells.append(prev[cells[-1]])
        cells.reverse()
        badlen = 0.0
        plen = 0.0
        for k in range(1, len(cells)):
            L = 0.02 * math.hypot(cells[k][0] - cells[k - 1][0], cells[k][1] - cells[k - 1][1])
            plen += L
            near_end = (math.hypot(GX[cells[k][0]] - x0, GY[cells[k][1]] - y0) < 0.045 or
                        math.hypot(GX[cells[k][0]] - x1, GY[cells[k][1]] - y1) < 0.045)
            if bad[cells[k]] and not near_end:
                badlen += L
        key = (round(badlen, 2), plen + 2.0 * (zc - zlow))
        if best is None or key < best[0]:
            best = (key, cells, zc, badlen, bad)
        if badlen == 0.0 and plen < math.hypot(x1 - x0, y1 - y0) + 0.03:
            break
    if best is None:
        return [(x1, y1)], min(zmax[s0], zmax[s1]), 9.0
    _, cells, zc, badlen, bad = best
    pts = [(GX[i], GY[j]) for i, j in cells]
    pts[0] = (x0, y0)
    pts[-1] = (x1, y1)

    def seg_ok(p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.01))
        for t in range(1, n):
            x = p[0] + (q[0] - p[0]) * t / n
            y = p[1] + (q[1] - p[1]) * t / n
            if math.hypot(x - x0, y - y0) < 0.045 or math.hypot(x - x1, y - y1) < 0.045:
                continue
            c = cell(x, y)
            if bad[c]:
                return False
        return True

    out = []
    k = 0
    while k < len(pts) - 1:
        m = len(pts) - 1
        while m > k + 1 and not seg_ok(pts[k], pts[m]):
            m -= 1
        out.append(pts[m])
        k = m
    return out, float(zc), badlen

# ----------------------------------------------------------------------------- pick and place
def grasp_geom(d):
    h = d.height()
    rel = 0.80 * h                       # grasp point above the doll's bottom
    width = [0.028, 0.039, 0.050, 0.061, 0.072][d.rank] if d.rank is not None else 0.07
    # the two smallest: pinch near the centre of mass (44% / 50% of the height) so the carry cannot swing them
    # (a 5 cm doll pinched at its head turned ~30 deg in the grip and was put down tilted); the housing still
    # clears their tops there
    if d.rank == 0:
        rel, width = 0.022, 0.038
    elif d.rank == 1:
        rel, width = 0.035, 0.048
    opening = min(1.0, (width + 0.035) / 0.109)
    return rel, opening


HEAD_KT = []


def head_refine(d, kind):
    """position of d from a head-camera mask near where it should be (both arms must be clear of it)"""
    try:
        if not HEAD_KT:
            HEAD_KT.append(cam_mats("cam_head"))
        K, Tm = HEAD_KT[0]
    except Exception as e:
        say("  head_refine err", e)
        return False
    hg = d.height()
    exp = project(K, Tm, [d.x, d.y, TABLE_Z + 0.5 * hg])
    prompts = [d.prompt] + [p for p in KINDS[kind] if p != d.prompt][:9]
    for p in prompts:
        s = safe_segment(p, "cam_head")
        if s is None or not s.found or s.centroid is None or (s.score or 0) < 0.25 or s.area_px < 60:
            continue
        off = math.hypot(s.centroid[0] - exp[0], s.centroid[1] - exp[1])
        if off < 30:
            P = ray_plane(K, Tm, s.centroid[0], s.centroid[1], TABLE_Z + 0.5 * hg)
            if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < 0.05:
                say("  head refine '%s' off=%dpx (%.3f,%.3f) -> (%.3f,%.3f)" % (p, off, d.x, d.y, P[0], P[1]))
                d.x, d.y = float(P[0]), float(P[1])
                return True
    say("  head refine: nothing near", d)
    return False


def pick(d, arm, kind):
    rel, opening = grasp_geom(d)
    if d.z_drop_off > 0.0:
        rel = max(0.020, rel - d.z_drop_off)
        say("  pick drop-adapt r%s drop=%d rel=%.3f" % (d.rank, d.drop_cnt, rel))
    hok = False
    if not d.fresh:
        x0, y0 = d.x, d.y
        hok = head_refine(d, kind)
        if hok and d.drop_cnt == 0 and math.hypot(d.x - x0, d.y - y0) < 0.010:
            d.fresh = True      # v18: the head camera finds it where it was: no wrist look
    if not d.fresh:
        if not look(d, kind, arm, keep_area=True):
            say("  pick: no fresh look for", d, "(head %s)" % hok)
            if kind != "duck":
                bh0, oa0 = d.bh, d.oarea
                oblique(d, kind, arm, refine=True)
                d.bh, d.oarea = bh0, oa0
    zg = TABLE_Z + rel
    grip(arm, robo.OPEN, opening=min(opening, 0.88) if opening < 0.9 else 1.0)
    za = max(zg + 0.05, TABLE_Z + d.height() + 0.03)
    if not AT_SURVEY[arm]:
        st = robo.state().arm(arm).tcp_pos
        if math.hypot(st[0] - d.x, st[1] - d.y) > 0.05 and st[2] > za + 0.03:
            mv_try(arm, [d.x, d.y, max(st[2], za)], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="over")
    r = mv_try(arm, [d.x, d.y, za], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="above")
    if not ok(r):
        say("  pick: above not reached", d)
        return None
    r = mv(arm, [d.x, d.y, zg], tag="down")
    if r is None or not ok(r, 0.015):
        say("  pick: descent failed", d, r.blocked if r else None)
        mv(arm, [d.x, d.y, za], tag="back-up")
        d.fresh = False
        return None
    g = grip(arm, robo.CLOSE)
    say("  grip %s op=%.3f w=%s hold=%s" % (arm, g.opening, g.width_m, g.holding))
    if not g.holding:
        grip(arm, robo.OPEN)
        mv(arm, [d.x, d.y, za], tag="miss-up")
        d.fresh = False
        return None
    return zg


def place(d, arm, zg_pick, X, Y, dolls):
    rel = zg_pick - TABLE_Z
    x_from, y_from = d.x, d.y
    pts, zc, badlen = plan_carry(d, arm, rel, d.x, d.y, X, Y, dolls)
    say("  carry zc=%.3f via %s%s" % (zc, [(round(a, 2), round(b, 2)) for a, b in pts[:-1]],
                                      " BAD %.2f" % badlen if badlen > 0 else ""))
    zc = max(zc, zg_pick + 0.03)
    for k in range(5):
        r = mv(arm, [d.x, d.y, zc], gripper=robo.CLOSE, tag="lift")
        if ok(r, 0.03) or (r is not None and r.steps_used > 0):
            break
        zc -= 0.03
        if zc < zg_pick + 0.02:
            break
    try:
        gop = robo.state().arm(arm).gripper
    except Exception:
        gop = 1.0
    if gop < 0.008:
        d.drop_cnt += 1
        d.z_drop_off = min(0.028, d.z_drop_off + 0.012)
        say("  lift: gripper empty (%.3f): dropped #%d (next z_off -%.3f)" % (gop, d.drop_cnt, d.z_drop_off))
        grip(arm, robo.OPEN)
        d.fresh = False
        return False
    r = None
    cur_z = float(robo.state().arm(arm).tcp_pos[2])
    if cur_z < zc - 0.015:
        pts, _, bad2 = plan_carry(d, arm, rel, d.x, d.y, X, Y, dolls, z_limit=cur_z)
        say("  carry replan @%.3f via %s%s" % (cur_z, [(round(a, 2), round(b, 2)) for a, b in pts[:-1]],
                                               " BAD %.2f" % bad2 if bad2 > 0 else ""))
    for (qx, qy) in pts:
        r = mv(arm, [qx, qy, cur_z], gripper=robo.CLOSE, tag="carry")
        if not ok(r, 0.02):
            r = mv(arm, [qx, qy, cur_z], gripper=robo.CLOSE, path="auto", tag="carry/a")
        if not ok(r, 0.02):
            # v19: retry carry IK failure via safe z-stepping & midpoint interpolation instead of dropping in place
            st_now = robo.state().arm(arm).tcp_pos
            sx, sy = float(st_now[0]), float(st_now[1])
            z_need, _ = carry_height(d, rel, sx, sy, qx, qy, dolls)
            z_floor = max(zg_pick + 0.03, min(cur_z, z_need - 0.015))
            z_cands = []
            for dz in (-0.015, -0.035, -0.060, 0.020):
                zt = round(cur_z + dz, 3)
                if zt >= z_floor and zt not in z_cands:
                    z_cands.append(zt)
            if round(z_floor, 3) not in z_cands:
                z_cands.append(round(z_floor, 3))
            for zt in z_cands:
                if abs(zt - cur_z) > 0.005:
                    mv(arm, [sx, sy, zt], gripper=robo.CLOSE, tag="carry/z", quiet=True)
                mx, my = 0.5 * (sx + qx), 0.5 * (sy + qy)
                if math.hypot(qx - sx, qy - sy) > 0.14:
                    rm = mv(arm, [mx, my, zt], gripper=robo.CLOSE, path="auto", tag="carry/mid", quiet=True)
                    if ok(rm, 0.025):
                        r = mv(arm, [qx, qy, zt], gripper=robo.CLOSE, path="auto", tag="carry/end")
                        if ok(r, 0.02):
                            cur_z = zt
                            break
                r = mv(arm, [qx, qy, zt], gripper=robo.CLOSE, path="auto", tag="carry/r")
                if ok(r, 0.02):
                    cur_z = zt
                    break
            if not ok(r, 0.02):
                # v19: try front/back detour at lower safe carry height when overhead carry hits IK limit
                st_now = robo.state().arm(arm).tcp_pos
                sx, sy = float(st_now[0]), float(st_now[1])
                for y_det in sorted((-0.26, -0.06, -0.28, -0.04), key=lambda yd: abs(yd - sy)):
                    z1, _ = carry_height(d, rel, sx, sy, sx, y_det, dolls)
                    z2, _ = carry_height(d, rel, sx, y_det, qx, y_det, dolls)
                    z3, _ = carry_height(d, rel, qx, y_det, qx, qy, dolls)
                    z_det = min(max(z1, z2, z3), zcap_path(arm, sx, y_det, qx, y_det) - 0.02)
                    if z_det < max(z1, z2, z3) - 0.015:
                        continue
                    say("  carry detour y=%.2f z=%.3f" % (y_det, z_det))
                    mv(arm, [sx, sy, z_det], gripper=robo.CLOSE, tag="det/z", quiet=True)
                    r1 = mv(arm, [sx, y_det, z_det], gripper=robo.CLOSE, path="auto", tag="det/1", quiet=True)
                    if not ok(r1, 0.025):
                        continue
                    r2 = mv(arm, [qx, y_det, z_det], gripper=robo.CLOSE, path="auto", tag="det/2", quiet=True)
                    if not ok(r2, 0.025):
                        continue
                    r = mv(arm, [qx, qy, z_det], gripper=robo.CLOSE, path="auto", tag="det/3")
                    if ok(r, 0.02):
                        cur_z = z_det
                        break
        if not ok(r, 0.02):
            break
    arrived = ok(r, 0.02)
    if not arrived:
        say("  carry failed; putting it down here")
        st = robo.state().arm(arm).tcp_pos
        X, Y = float(st[0]), float(st[1])
    # v16: the taller dolls are pressed 6 mm "into" the table before the release: a doll that swung in the grip
    # (it hangs from the pad line, a pivot) is turned flat onto its base by the table instead of being let go tilted
    # (probe 1017-141311 random 15: the 13 cm doll, released tilted, fell over as the gripper rose)
    zp = TABLE_Z + rel + (0.006 if (d.rank is not None and d.rank <= 1) else -0.006)
    mv(arm, [X, Y, zp], gripper=robo.CLOSE, tag="lower", quiet=True)
    if d.rank is None or d.rank >= 2:
        grip(arm, robo.CLOSE)
    grip(arm, robo.OPEN)
    st = robo.state().arm(arm).tcp_pos
    mv(arm, [st[0], st[1], max(st[2] + 0.07, 0.97)], gripper=robo.OPEN, tag="release-up")
    AT_SURVEY[arm] = False
    d.x, d.y = float(X), float(Y)
    for o in dolls:
        if o is not d and (math.hypot(o.x - X, o.y - Y) < 0.17 or math.hypot(o.x - x_from, o.y - y_from) < 0.15):
            o.fresh = False
    d.fresh = False
    return arrived


# ----------------------------------------------------------------------------- main
def arm_for(x):
    return "left" if x < 0 else "right"


LAST = [None]


def choose_handover_spot(dolls, d, a1, a2, Y, XS, xs_mid, ys_mid):
    """v22: select handover spot with finger clearance and minimal two-leg carry collision (badlen)"""
    rel, _ = grasp_geom(d)
    cands = []
    for xm in np.arange(-0.08, 0.0801, 0.02):
        xm = round(float(xm), 3)
        for y in ys_mid:
            y = round(float(y), 3)
            if not (can(a1, xm, y, d) and can(a2, xm, y, d)):
                continue
            c = free_spot(dolls, d, [xm], [y], Y, XS)[0]
            cands.append((c, xm, y))
    if not cands:
        return free_spot(dolls, d, xs_mid, ys_mid, Y, XS)
    cands.sort(key=lambda t: (t[0] < 0.0, t[0] < 0.005, -(t[0] - 0.1 * abs(t[1]))))
    best = None
    for c, xm, y in cands[:10]:
        _, _, b1 = plan_carry(d, a1, rel, d.x, d.y, xm, y, dolls)
        _, _, b2 = plan_carry(d, a2, rel, xm, y, d.slot[0], d.slot[1], dolls)
        key = (c < 0.0, round(b1 + b2, 2), c < 0.005, -(c - 0.1 * abs(xm)))
        if best is None or key < best[0]:
            best = (key, (c - 0.1 * abs(xm), xm, y))
    return best[1]


def choose_park_spot(dolls, blk, pending, arm, Y, XS, xs, ys_all, xs_ext, ys_ext):
    """v22: choose an unblocking park spot that also has safe carry headroom and minimal carry badlen"""
    bx, by = blk.x, blk.y
    rel_b, _ = grasp_geom(blk)
    z_safe = TABLE_Z + rel_b + 0.07
    cands = []
    saved_cl = list(CLUTTER)
    # v16: when no spot unblocks the slots, look again without the clutter map, then over a wider area
    for npass in range(3):
        if npass >= 1:
            if any(not c[0] for c in cands):
                break
            if npass == 1:
                say("  park: no unblocking spot off the clutter map; ignoring it")
                del CLUTTER[:]
            else:
                say("  park: no unblocking spot; wider search")
        for x in (xs if npass < 2 else xs_ext):
            for y in (ys_all if npass < 2 else ys_ext):
                if not can(arm, x, y, blk):
                    continue
                c = free_spot(dolls, blk, [x], [y], Y, XS)
                if c[0] < -0.005 or math.hypot(x - bx, y - by) < 0.04:
                    continue
                blk.x, blk.y = x, y
                still = any(blk in slot_blockers(o, dolls, o.slot[0], o.slot[1]) for o in pending if o is not blk)
                blk.x, blk.y = bx, by
                low_z = (zcap(arm, x, y) - 0.025) < z_safe
                cands.append((still, low_z, -c[0], float(x), float(y)))
    CLUTTER[:] = saved_cl
    if not cands:
        return None, True
    if any(not t[0] for t in cands):
        cands = [t for t in cands if not t[0]]
    cands.sort(key=lambda t: (t[0], t[1], t[2] + 0.15 * math.hypot(t[3] - bx, t[4] - by)))
    best = None
    for still, low_z, neg_c, x, y in cands[:12]:
        _, _, badlen = plan_carry(blk, arm, rel_b, bx, by, x, y, dolls)
        key = (still, round(badlen, 2), low_z, neg_c + 0.15 * math.hypot(x - bx, y - by))
        if best is None or key < best[0]:
            best = (key, (-neg_c, x, y), still)
    return best[1], best[2]


def run_moves(dolls, kind, Y, XS, max_moves=14):
    xs_mid = [-0.04, -0.02, 0.0, 0.02, 0.04]
    ys_mid = list(np.arange(-0.24, -0.079, 0.02))     # v22: include y=-0.08 so handover clears mid-row dolls
    ys_all = list(np.arange(-0.24, -0.079, 0.02))
    moves = 0
    parks = {}
    while moves < max_moves:
        pending = [d for d in dolls if not d.done]
        if not pending:
            break
        if robo.state().truncated:
            break
        if NA[0] > LIM[0] - 100:
            say("budget low, stop moving (NA %d)" % NA[0])
            break
        free = [d for d in pending if not slot_blockers(d, dolls, d.slot[0], d.slot[1])]
        if free:
            def direct(d):
                X = d.slot[0]
                return (d.x <= REACH["left"][1] and X <= REACH["left"][1]) or (d.x >= REACH["right"][0] and X >= REACH["right"][0])
            def arm_of(d):
                X = d.slot[0]
                if not direct(d):
                    return arm_for(d.x)
                lok = d.x <= REACH["left"][1] and X <= REACH["left"][1]
                rok = d.x >= REACH["right"][0] and X >= REACH["right"][0]
                return "left" if (lok and (not rok or (d.x + X) / 2 < 0)) else "right"
            # v18/v19: defer repeatedly-dropped dolls; direct moves first; then same arm
            free.sort(key=lambda d: (d.drop_cnt >= 2, not direct(d), arm_of(d) != LAST[0], abs(d.x - d.slot[0]) + abs(d.y - d.slot[1])))
            d = free[0]
            X, Y0 = d.slot
            if direct(d):
                arm = arm_of(d)
                say("move %s -> slot %d (%.3f,%.3f) by %s NA %d" % (d, d.rank, X, Y0, arm, NA[0]))
                use_arm(arm)
                LAST[0] = arm
                zg = pick(d, arm, kind)
                if zg is None:
                    zg = pick(d, arm, kind)
                if zg is None:
                    say("  pick failed twice")
                    to_survey(arm)
                    moves += 1
                    d.give_up = True
                    d.done = True   # give up on it for this pass
                    continue
                if place(d, arm, zg, X, Y0, dolls):
                    d.done = True
                    d.give_up = False
                    d.drop_cnt = 0
                elif d.drop_cnt >= 3:
                    say("  dropped 3 times; deferring to check_and_repair")
                    d.give_up = True
                    d.done = True
                retreat(arm)
            else:
                a1 = arm_for(d.x)
                a2 = "right" if a1 == "left" else "left"
                spot = choose_handover_spot(dolls, d, a1, a2, Y, XS, xs_mid, ys_mid)
                say("handover %s via (%.3f,%.3f) %s->%s NA %d" % (d, spot[1], spot[2], a1, a2, NA[0]))
                use_arm(a1)
                LAST[0] = a2
                zg = pick(d, a1, kind)
                if zg is None:
                    zg = pick(d, a1, kind)
                if zg is None:
                    to_survey(a1)
                    d.give_up = True
                    d.done = True
                    moves += 1
                    continue
                if place(d, a1, zg, spot[1], spot[2], dolls):
                    d.drop_cnt = 0
                elif d.drop_cnt >= 3:
                    say("  handover dropped 3 times; deferring")
                    d.give_up = True
                    d.done = True
                retreat(a1)
            moves += 1
            continue
        # cycle: park a blocker
        blk = None
        for d in pending:
            for o in slot_blockers(d, dolls, d.slot[0], d.slot[1]):
                if not o.done or o in pending:
                    blk = o
                    break
            if blk:
                break
        if blk is None:
            say("blocked by placed dolls; stop")
            break
        arm = arm_for(blk.x)
        lo, hi = REACH[arm]
        xs = [x for x in np.arange(-0.44, 0.441, 0.04) if lo <= x <= hi]
        bx, by = blk.x, blk.y
        xs_ext = [x for x in np.arange(-0.46, 0.461, 0.02) if lo <= x <= hi]
        ys_ext = list(np.arange(-0.28, -0.029, 0.02))
        spot, still_blk = choose_park_spot(dolls, blk, pending, arm, Y, XS, xs, ys_all, xs_ext, ys_ext)
        if spot is not None and still_blk:
            say("  park: no spot unblocks the slots")
        if spot is None:
            spot = free_spot(dolls, blk, xs, ys_all, Y, XS)
            say("  park: fallback spot", spot)
            if math.hypot(spot[1] - bx, spot[2] - by) < 0.03:
                say("park: no spot for", blk, "; stop")
                break
        parks[id(blk)] = parks.get(id(blk), 0) + 1
        if parks[id(blk)] > 2:
            say("park: parked twice already; stop")
            break
        say("park %s at (%.3f,%.3f) by %s NA %d" % (blk, spot[1], spot[2], arm, NA[0]))
        use_arm(arm)
        LAST[0] = arm
        zg = pick(blk, arm, kind)
        if zg is None:
            zg = pick(blk, arm, kind)
        if zg is not None:
            place(blk, arm, zg, spot[1], spot[2], dolls)
            retreat(arm)
        else:
            to_survey(arm)
        moves += 1



# ----------------------------------------------------------------------------- check and repair (v16)
# RoboDojo ends the episode the moment its check passes, and the check needs both arms home: so a program that is
# still running after both arms went home knows the row is wrong (LESSONS 197).  Each doll is then looked at in its
# slot (oblique look: box height -> upright or lying; straight-down look for ducks); dolls not found there or found
# off the row are searched for in the head image and moved again with the remaining native actions.
def finish(dolls, tag):
    for arm in ("left", "right"):
        grip(arm, robo.OPEN)
    for arm in ("left", "right"):
        if not AT_SURVEY[arm]:
            to_survey(arm)
    for arm in ("left", "right"):
        go_home(arm)
        AT_SURVEY[arm] = False
    h = count(robo.home("both"))
    say("final%s:" % tag, [d for d in sorted(dolls, key=lambda d: d.rank)])
    say("home", h.reached, "NA", NA[0], "%.0fs" % (time.time() - T0))
    # the check can lag a step: one more (cheap) action; if the episode ended, the next call raises
    count(robo.set_gripper("left", robo.OPEN))
    count(robo.set_gripper("right", robo.OPEN))
    return not robo.state().truncated


def verify_doll(d, kind):
    X, Yd = d.slot
    d.x, d.y = X, Yd
    d.fresh = False
    d.check_sz = None
    arm = arm_for(X)
    newbh = None
    if kind != "duck":
        bh0, oa0 = d.bh, d.oarea
        d.bh = None
        found = oblique(d, kind, arm, refine=True)
        newbh = d.bh
        d.bh, d.oarea = bh0, oa0
        if not found:
            found = look(d, kind, arm, keep_area=True)
        # v23: keep check_sz strictly in oblique bh units for non-ducks (never let look() area overwrite it)
        d.check_sz = float(newbh) if (newbh is not None and 40 < newbh < 230) else None
    else:
        found = look(d, kind, arm, keep_area=True)
    if not found:
        return "missing", newbh
    if newbh is not None and newbh < 0.72 * OBL_BH[d.rank]:
        return "lying", newbh
    if abs(d.y - Yd) > 0.013 or abs(d.x - X) > 0.03:
        return "off", newbh
    return "ok", newbh


def head_candidates(known, kind):
    out = []
    if hasattr(robo, "detect_candidates"):
        try:
            cands = robo.detect_candidates(
                "cam_head",
                prompts=HEAD_MULTI_PROMPTS[kind],
                plane_z=TABLE_Z + 0.035,
                min_score=0.25,
                workspace_xy=[-0.50, 0.50, -0.31, 0.0],
                exclude_circles_xyr=[[float(kx), float(ky), 0.05] for kx, ky in known],
                geom_bounds={"min_area_px": 50, "max_area_px": 22000, "max_aspect": 3.5},
                exclude_robot=True,
                dedup_radius_m=0.04,
                early_stop_on_hit=False,
                max_candidates=8,
                return_masks=False,
            )
            for c in cands:
                xy = c.get("xy")
                if xy and len(xy) >= 2:
                    out.append((float(xy[0]), float(xy[1]), float(c.get("score") or 0.5),
                                str(c.get("prompt") or HEAD_MULTI_PROMPTS[kind][0])))
        except Exception as e:
            say("  head_mc cands err", e)
    try:
        K, Tm = cam_mats("cam_head")
    except Exception as e:
        say("  head cands err", e)
        return out
    for p in KINDS[kind]:
        s = safe_segment(p, "cam_head")
        if s is None or not s.found or s.centroid is None or (s.score or 0) < 0.3 or s.area_px < 60:
            continue
        P = ray_plane(K, Tm, s.centroid[0], s.centroid[1], TABLE_Z + 0.035)
        if P is None or not (-0.50 <= P[0] <= 0.50 and -0.31 <= P[1] <= 0.0):
            continue
        if any(math.hypot(P[0] - kx, P[1] - ky) < 0.05 for kx, ky in known):
            continue
        if any(math.hypot(P[0] - c[0], P[1] - c[1]) < 0.04 for c in out):
            continue
        out.append((float(P[0]), float(P[1]), float(s.score or 0), p))
    return out


def check_monotonic_order(dolls, kind, Y, XS):
    """v20: detect rank inversions among dolls standing in slots via measured check_sz and mark only inverted ones"""
    if len(dolls) != 5:
        return False
    ordered = sorted(dolls, key=lambda d: d.rank)
    meas = [(k, d, d.check_sz) for k, d in enumerate(ordered) if d.check_sz is not None and d.check_sz > 0]
    if len(meas) < 4:
        return False
    # Check if any earlier slot has a significantly larger measured size than a later slot (>12% margin)
    inverted = False
    for a in range(len(meas)):
        for b in range(a + 1, len(meas)):
            if meas[a][2] > meas[b][2] * 1.12:
                inverted = True
                break
        if inverted:
            break
    if not inverted:
        return False
    say("  check order inversion detected:", [(d.rank, round(d.check_sz, 1) if d.check_sz else None) for d in ordered])
    if len(meas) == 5:
        by_sz = sorted(ordered, key=lambda d: d.check_sz)
        new_ranks = {id(d): nr for nr, d in enumerate(by_sz)}
    else:
        by_sz = sorted([d for _, d, _ in meas], key=lambda d: d.check_sz)
        if kind != "duck":
            fr = fit_table([d.check_sz for d in by_sz], OBL_BH)
            used = list(fr[1])
        else:
            fr = fit_ranks([d.check_sz for d in by_sz], kind)
            used = list(fr[1])
        new_ranks = {id(d): nr for d, nr in zip(by_sz, used)}
        free = [r for r in range(5) if r not in used]
        rest = [d for d in ordered if id(d) not in new_ranks]
        for d, nr in zip(rest, free):
            new_ranks[id(d)] = nr
    changed = 0
    for d in ordered:
        nr = new_ranks[id(d)]
        if nr != d.rank:
            say("  swap rank %d -> %d (%.3f,%.3f) -> slot (%.3f,%.3f)" % (d.rank, nr, d.x, d.y, XS[nr], Y))
            d.rank = nr
            d.slot = (XS[nr], Y)
            d.done = False
            d.give_up = False
            d.drop_cnt = 0
            d.z_drop_off = 0.0
            d.fresh = False
            changed += 1
    return changed >= 2


def check_and_repair(dolls, kind, Y, XS):
    for rnd in range(2):
        if NA[0] > LIM[0] - 200:
            say("check: budget too low (%d)" % NA[0])
            return
        say("CHECK %d: still running at NA %d" % (rnd, NA[0]))
        for arm in ("left", "right"):
            to_survey(arm)
        st = {}
        # v19: check dolls that gave up or were not placed first so budget limits never skip them
        check_order = sorted(dolls, key=lambda d: (not d.give_up and d.done, d.slot[0]))
        for d in check_order:
            if NA[0] > LIM[0] - 160:
                break
            st[id(d)] = verify_doll(d, kind)
            say("  check r%d -> %s bh=%s (%.3f,%.3f)" % (d.rank, st[id(d)][0], st[id(d)][1], d.x, d.y))
        for arm in ("left", "right"):
            to_survey(arm)
        bad = [d for d in dolls if id(d) in st and st[id(d)][0] in ("missing", "off")]
        if not bad:
            if check_monotonic_order(dolls, kind, Y, XS):
                run_moves(dolls, kind, Y, XS, max_moves=6)
                if not finish(dolls, " after reorder %d" % rnd):
                    return
                continue
            say("check: nothing to repair")
            return
        # v19: keep already-placed unchecked dolls in known so head_candidates never grabs a placed doll
        known = []
        for d in dolls:
            if id(d) in st:
                if st[id(d)][0] in ("ok", "lying", "off"):
                    known.append((d.x, d.y))
            elif d.done and not d.give_up and d.slot is not None:
                known.append((d.slot[0], d.slot[1]))
                known.append((d.x, d.y))
        missing = [d for d in bad if st[id(d)][0] == "missing"]
        cands = head_candidates(known, kind) if missing else []
        say("  repair: off %d, missing %d, head candidates %s" % (len(bad) - len(missing), len(missing),
            [(round(c[0], 3), round(c[1], 3), round(c[2], 2)) for c in cands]))
        if missing and cands:
            if len(missing) == 1:
                c = max(cands, key=lambda c: c[2])
                missing[0].x, missing[0].y = c[0], c[1]
            else:
                import itertools
                dds = []
                for c in cands[:4]:
                    dd = Doll([c[0], c[1], TABLE_Z + 0.04], {"score": c[2], "prompt": c[3]})
                    if kind != "duck":
                        if not oblique(dd, kind, arm_for(dd.x)):
                            look(dd, kind, arm_for(dd.x))
                    else:
                        look(dd, kind, arm_for(dd.x))
                    dds.append(dd)
                for arm in ("left", "right"):
                    to_survey(arm)
                # v21: min-scale-error injective matching so len(measured) < len(missing) never assigns r4 to r0
                def match_err(dd, d):
                    if dd.bh is not None and 40 < dd.bh < 230:
                        return abs(math.log(dd.bh / OBL_BH[d.rank]))
                    if dd.sam is not None and area_ok(dd.sam, kind):
                        return min(abs(math.log(dd.sam / t[d.rank])) for t in TABLES[kind])
                    if dd.blob is not None and area_ok(dd.blob, kind):
                        return min(abs(math.log(dd.blob / t[d.rank])) for t in TABLES[kind]) + 0.15
                    return None
                meas_dds = [dd for dd in dds if any(match_err(dd, d) is not None for d in missing)]
                unmeas_dds = [dd for dd in dds if dd not in meas_dds]
                assigned_d = set()
                assigned_dd = set()
                if meas_dds:
                    m_sub = sorted(meas_dds, key=lambda x: -x.score)[:len(missing)]
                    best_m = None
                    for target_perm in itertools.permutations(missing, len(m_sub)):
                        errs = [match_err(dd, d) for dd, d in zip(m_sub, target_perm)]
                        if any(e is None for e in errs):
                            continue
                        tot_e = sum(errs)
                        if best_m is None or tot_e < best_m[0]:
                            best_m = (tot_e, list(zip(m_sub, target_perm)))
                    if best_m is not None:
                        for dd, d in best_m[1]:
                            d.x, d.y = dd.x, dd.y
                            assigned_d.add(id(d))
                            assigned_dd.add(id(dd))
                rem_d = [d for d in sorted(missing, key=lambda d: d.rank) if id(d) not in assigned_d]
                rem_dd = sorted([dd for dd in dds if id(dd) not in assigned_dd], key=lambda x: -x.score)
                for d, dd in zip(rem_d, rem_dd):
                    d.x, d.y = dd.x, dd.y
        for d in bad:
            near = abs(d.x - d.slot[0]) < 0.02 and abs(d.y - d.slot[1]) < 0.012
            if d.slot and not near and (st[id(d)][0] == "off" or (d.x, d.y) != d.slot):
                d.done = False
                d.give_up = False
                d.drop_cnt = 0
                d.fresh = False
                say("  redo", d, "->", d.slot)
        if not any(not d.done for d in dolls):
            return
        run_moves(dolls, kind, Y, XS, max_moves=6)
        if not finish(dolls, " after repair %d" % rnd):
            return

def head_box_for_doll(d, K, Tm, H=480, W=640):
    if d.head_box is not None and len(d.head_box) >= 4:
        x0, y0, x1, y1 = [float(v) for v in d.head_box[:4]]
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            return [max(0.0, x0), max(0.0, y0), min(float(W - 1), x1), min(float(H - 1), y1)]
    h = max(0.05, d.height())
    v0, u0, z0 = project(K, Tm, [d.x, d.y, TABLE_Z])
    v1, u1, z1 = project(K, Tm, [d.x, d.y, TABLE_Z + h])
    if z0 <= 0.05 or z1 <= 0.05:
        return None
    half_w = max(10.0, 0.45 * abs(float(v0) - float(v1)))
    x0 = max(0.0, min(float(u0), float(u1)) - half_w)
    x1 = min(float(W - 1), max(float(u0), float(u1)) + half_w)
    y0 = max(0.0, min(float(v0), float(v1)) - 4.0)
    y1 = min(float(H - 1), max(float(v0), float(v1)) + 4.0)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return [x0, y0, x1, y1]


def dinov2_select_five(dolls, kind, qual_fn):
    """v20: select the 5 most appearance-consistent & distinct-size dolls via cam_head DINOv2 5-clique"""
    if len(dolls) <= 5 or not hasattr(robo, "embed_regions"):
        return sorted(dolls, key=lambda d: -qual_fn(d))[:5]
    pool = sorted(dolls, key=lambda d: -qual_fn(d))[:10]
    try:
        K, Tm = cam_mats("cam_head")
    except Exception as e:
        say("  dinov2 cam err", e)
        return pool[:5]
    rm = None
    if hasattr(robo, "robot_mask"):
        try:
            rm = np.asarray(robo.robot_mask("cam_head", pad_px=2.0, scale=0.85, between=True), dtype=bool)
        except Exception:
            rm = None
    boxes, valid_idx = [], []
    for i, d in enumerate(pool):
        bb = head_box_for_doll(d, K, Tm)
        if bb is None:
            continue
        if rm is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in bb]
            sub = rm[max(0, y0):min(480, y1), max(0, x0):min(640, x1)]
            if sub.size > 0 and float(sub.mean()) > 0.40:
                continue
        boxes.append(bb)
        valid_idx.append(i)
    if len(valid_idx) < 5:
        return pool[:5]
    try:
        embs = np.asarray(robo.embed_regions("cam_head", boxes, pad_ratio=0.10, mode="bbox_cls"), dtype=np.float32)
    except Exception as e:
        say("  dinov2 embed err", e)
        return pool[:5]
    if len(embs) != len(valid_idx):
        return pool[:5]
    S = embs @ embs.T
    idx_to_pos = {vi: pi for pi, vi in enumerate(valid_idx)}
    for vi, pi in idx_to_pos.items():
        others = sorted([float(S[pi, pj]) for pj in range(len(valid_idx)) if pj != pi], reverse=True)
        k_top = min(3, len(others))
        pool[vi].dino_sim = sum(others[:k_top]) / max(1, k_top)
    say("  dinov2 sims:", [(round(pool[vi].x, 3), round(pool[vi].y, 3), pool[vi].src,
                          round(pool[vi].dino_sim, 3), round(qual_fn(pool[vi]), 2)) for vi in valid_idx])
    import itertools
    best = None
    for sub in itertools.combinations(valid_idx, 5):
        pos = [idx_to_pos[i] for i in sub]
        pair_sims = [float(S[pos[a], pos[b]]) for a in range(5) for b in range(a + 1, 5)]
        mean_sim = sum(pair_sims) / 10.0
        min_mem = min(sum(float(S[pos[a], pos[b]]) for b in range(5) if b != a) / 4.0 for a in range(5))
        avg_q = sum(qual_fn(pool[i]) for i in sub) / 5.0
        fit_pen = 0.0
        if kind != "duck":
            bhs = sorted(pool[i].bh for i in sub if pool[i].bh and 45 < pool[i].bh < 215)
            if len(bhs) >= 3:
                fr = fit_table(bhs, OBL_BH)
                fit_pen = min(1.5, 0.04 * fr[0])
        else:
            sams = sorted(pool[i].sam for i in sub if pool[i].sam and area_ok(pool[i].sam, kind))
            if len(sams) >= 3:
                fr = fit_ranks(sams, kind)
                fit_pen = min(1.5, 0.04 * fr[0])
        sc = 1.6 * min_mem + 1.0 * mean_sim + 0.08 * avg_q - fit_pen
        if best is None or sc > best[0]:
            best = (sc, sub, min_mem, mean_sim, fit_pen)
    chosen = [pool[i] for i in best[1]]
    dropped = [pool[i] for i in range(len(pool)) if i not in best[1]]
    say("  dinov2 selected 5 (min_mem=%.3f mean=%.3f fit_pen=%.2f) dropped=%s" % (
        best[2], best[3], best[4],
        [(round(d.x, 3), round(d.y, 3), d.src, round(d.dino_sim, 3) if d.dino_sim else None) for d in dropped]))
    return chosen


def main():
    say("task:", robo.task)
    for arm in ("left", "right"):
        to_survey(arm)
    kind = choose_kind()
    KIND[0] = kind
    dolls = sweep(kind)
    say("sweep: %d candidates, %.0fs" % (len(dolls), time.time() - T0))
    # look at every candidate straight down from the fixed height; one arm at a time (outside in);
    # an arm whose side has unconfirmed or too few dolls searches its half of the spawn region in tiles
    for arm, group in (("left", sorted([d for d in dolls if d.x < 0], key=lambda d: d.x)),
                       ("right", sorted([d for d in dolls if d.x >= 0], key=lambda d: -d.x))):
        for d in group:
            if kind != "duck":
                # v18: the oblique look measures height and position; the straight-down look only when it fails
                if oblique(d, kind, arm):
                    d.looked = True
                else:
                    look(d, kind, arm)
            else:
                look(d, kind, arm)
        to_survey(arm)
    def confirmed(d):
        return (d.sam is not None and area_ok(d.sam, kind)) or (d.bh is not None and 45 < d.bh < 215)
    conf = [d for d in dolls if confirmed(d)]
    say("confirmed %d of %d, NA %d, %.0fs" % (len(conf), len(dolls), NA[0], time.time() - T0))
    reserve = []
    if len(conf) < 5 and NA[0] < 400:
        for arm in ("left", "right"):
            new = tile_search(dolls, kind, arm)
            for d in new:
                if kind != "duck":
                    if oblique(d, kind, arm):
                        d.looked = True
                    else:
                        look(d, kind, arm)
                else:
                    look(d, kind, arm)
                if confirmed(d):
                    dolls.append(d)
                else:
                    reserve.append(d)
                    say("  tile candidate not confirmed", d)
            to_survey(arm)
    # merge duplicates (the looks may have moved two readings of one doll together)
    def qual(d):
        q = d.score
        if d.bh is not None:
            q += 2.5 if 45 < d.bh < 215 else -2.0
        elif d.obl_seen:
            q += 1.5
        if d.sam is not None:
            q += 2.0 if area_ok(d.sam, kind) else -3.0
        elif d.blob is not None:
            q += 0.5 if area_ok(d.blob, kind) else -1.0
        if d.src == "blob":
            q -= 0.5
        elif d.src == "tile_generic":
            q -= 0.8
        return q
    def spawn_ok(d):
        return -0.475 <= d.x <= 0.475 and -0.275 <= d.y <= -0.025
    for d in dolls:
        if not spawn_ok(d):
            say("  outside the spawn region, dropped:", d)
    dolls = [d for d in dolls if spawn_ok(d)]
    uniq = []
    for d in sorted(dolls, key=lambda d: -qual(d)):
        if all(math.hypot(d.x - u.x, d.y - u.y) > 0.035 for u in uniq):
            uniq.append(d)
    dolls = uniq
    say("candidates:", [(round(d.x, 3), round(d.y, 3), d.src, int(d.sam) if d.sam else None, round(qual(d), 2)) for d in dolls])
    if len(dolls) > 5:
        dolls = dinov2_select_five(dolls, kind, qual)
    # v19: filter reserve by spawn_ok() and prefer plausible blob area before raw score
    res_ok = [d for d in reserve if spawn_ok(d)]
    for d in sorted(res_ok, key=lambda d: (-(1 if (d.blob and area_ok(d.blob, kind)) else 0), -d.score)):
        if len(dolls) < 5 and all(math.hypot(d.x - u.x, d.y - u.y) > 0.035 for u in dolls):
            say("  unconfirmed tile candidate kept", d)
            dolls.append(d)
    if len(dolls) < 5:
        n = saliency_candidates(dolls, kind, 5 - len(dolls))
        say("saliency added", n)
        for d in dolls:
            if not d.looked:
                look(d, kind, arm_for(d.x))
                if kind != "duck":
                    oblique(d, kind, arm_for(d.x))
        for arm in ("left", "right"):
            to_survey(arm)
    if len(dolls) < 5:
        say("FEWER THAN 5 DOLLS")
    rank_dolls(dolls, kind)
    say("dolls:", sorted(dolls, key=lambda d: d.rank), "NA", NA[0], "%.0fs" % (time.time() - T0))
    build_clutter(dolls)
    plan = plan_row(dolls)
    _, Y, XS = plan
    say("row Y=%.3f XS=%s" % (Y, [round(x, 3) for x in XS]))
    for d in dolls:
        d.slot = (XS[d.rank], Y)
        if math.hypot(d.x - d.slot[0], d.y - d.slot[1]) < 0.012:
            d.done = True
    run_moves(dolls, kind, Y, XS)
    if finish(dolls, ""):
        check_and_repair(dolls, kind, Y, XS)


try:
    main()
except Exception as e:
    say("EXCEPTION", repr(e))
    try:
        for arm in ("left", "right"):
            robo.set_gripper(arm, robo.OPEN)
        robo.home("both")
        robo.home("both")
    except BaseException as e2:
        print("finish err", repr(e2))
except BaseException as e:
    print("episode finished:", repr(e))
