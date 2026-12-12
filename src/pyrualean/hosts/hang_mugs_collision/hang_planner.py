"""Read-only 6D approach, insertion, seating and release planner from estimated CAD.

Selects a reachable, collision-checked (peg, support depth, wrist orientation)
that minimizes gravity-vector change relative to the observed grip (preventing
post-observation carry slip) and verifies release clearance before approaching.
No simulator object poses, depth, or contact states are accessed.
"""
import copy, math, time
import numpy as np
from scipy.spatial.transform import Rotation
from . import rack_parts, release_clearance, validate_motion, check_pose, bases_from_joints
from .. import robodojo_kinematics as kin
from ...hang_mugs_geometry import model, segment_mesh_gap

TAN22 = math.tan(math.radians(22.0))
THREAD_AIMS = {
    0: [0.070284178, 0.0, 0.057372412],
    1: [0.062663058, 0.0, 0.038938867],
    2: [0.046920121, 0.0, 0.034333986],
    3: [0.047879985, 0.0, 0.048183904],
    4: [0.043141401, 0.0, 0.037141620],
    5: [0.046835354, 0.0, 0.041933168],
    6: [0.046417725, 0.0, 0.045857491],
    7: [0.047566896, 0.0, 0.034290619],
    8: [0.051907255, 0.0, 0.037323654],
    9: [0.038510574, 0.0, 0.052504025],
    10: [0.044098589, 0.0, 0.046683256],
    11: [0.053409347, 0.0, 0.052716365],
    12: [0.056236469, 0.0, 0.045865342],
    13: [0.056236469, 0.0, 0.045865342],
    14: [0.059095489, 0.0, 0.038208563],
}


def _rot(pitch, yaw, roll=0.0):
    a, p, q = math.radians(90.0 + yaw), math.radians(pitch), math.radians(roll)
    Rz = np.array([[math.cos(a), -math.sin(a), 0.], [math.sin(a), math.cos(a), 0.], [0., 0., 1.]])
    Ry = np.array([[math.cos(p), 0., math.sin(p)], [0., 1., 0.], [-math.sin(p), 0., math.cos(p)]])
    Rx = np.array([[1., 0., 0.], [0., math.cos(q), -math.sin(q)], [0., math.sin(q), math.cos(q)]])
    return Rz @ Ry @ Rx


def plan_hang(state, arm, scene, candidate_pegs=None, commands=None, max_seconds=25.0):
    commands = dict(commands or {})
    commands[arm] = 0.0
    other = 'right' if arm == 'left' else 'left'
    commands.setdefault(other, 0.8)
    started = time.monotonic()
    stats = dict(candidates=0, ik_pass=0, static_pass=0, release_pass=0, path_pass=0)

    def done(ok, reason, **kw):
        return dict(accepted=ok, reason=reason, seconds=time.monotonic() - started, stats=stats, **kw)

    if not isinstance(scene, dict) or arm not in scene.get('held', {}):
        return done(False, 'held mug required')
    held = scene['held'][arm]
    if not held.get('observed'):
        return done(False, 'observed held pose required')

    m_id = int(held['model'])
    relR = np.asarray(held['R'], float)
    relt = np.asarray(held['t'], float)
    cad = model(m_id)
    Hm = scene['rack']
    hx, hy, psi = [float(v) for v in scene['pose']]
    parts = rack_parts(scene)
    pad = float(scene.get('padding_m', 0.003))

    q_init = np.asarray(state[arm + '_arm_joint_state'], float)
    fk_init = kin.fk(arm, q_init)
    Rg_obs = fk_init[:3, :3]
    tcp_init = kin.tcp(fk_init)
    g_in_obs = Rg_obs.T @ np.array([0., 0., -1.])
    bases = bases_from_joints(state)

    if not candidate_pegs:
        side_idx = '1' if arm == 'left' else '0'
        if m_id == 14:
            candidate_pegs = ['mid:1', f'low:{side_idx}', f'high:{side_idx}']
        else:
            candidate_pegs = [f'low:{side_idx}', f'high:{side_idx}', 'mid:1']

    aim_points = [np.asarray(THREAD_AIMS.get(m_id, cad['hole_center']), float)]
    if np.linalg.norm(aim_points[0] - cad['hole_center']) > 0.002:
        aim_points.append(np.asarray(cad['hole_center'], float))
    # v54: CAD-verified outward handle-aperture fallback aims (further from link7/link8 fingertips)
    # used only if primary aim_points find no deep guarded hang on a peg.
    peg_rad_check = float(Hm.get('peg_r', 0.0045)) + min(pad, 0.0015)
    outward_aims = []
    for dx_m in (0.004, 0.0025):
        cand_aim = aim_points[0] + np.array([dx_m, 0.0, 0.0])
        a_seg = cand_aim + np.array([0.0, -0.03, 0.0])
        b_seg = cand_aim + np.array([0.0, 0.03, 0.0])
        if segment_mesh_gap(a_seg, b_seg, peg_rad_check, cad, limit=0.015) - 0.0005 >= 0.001:
            outward_aims.append(cand_aim)

    yv = np.array([-math.sin(psi), math.cos(psi), 0.])
    fallback_deep_plan = None
    fallback_peg_plan = None

    for peg_name in candidate_pegs:
        peg_part = next((p for p in parts if p[0] == peg_name), None)
        if peg_part is None or peg_name == 'pole':
            continue
        level, sidx = peg_name.split(':')
        peg_ang = psi + (math.pi / 2. if level == 'mid' else 0.) + (math.pi if sidx == '1' else 0.)
        outward = np.array([math.cos(peg_ang), math.sin(peg_ang), 0.])
        peg_axis = outward * math.cos(math.radians(22.0)) + np.array([0., 0., math.sin(math.radians(22.0))])
        supp_z = -outward * math.sin(math.radians(22.0)) + np.array([0., 0., math.cos(math.radians(22.0))])

        # Build candidate gripper orientations (Rg) and sort by minimal gravity-vector change
        orient_cands = []
        if m_id == 14 and peg_name == 'mid:1':
            # Model 14 on front y-peg: preserve +15..+30 deg bias so mouth faces -x' (native frame check)
            psid = math.degrees(psi)
            for p_deg in (40., 32., 48., 25.):
                for b_deg in (18., 28., 12., 34.):
                    hyaw = (psid + b_deg - 90. + 180.) % 360. - 180.
                    # Align starting from observed Rm vs nominal rim pinch
                    R_nom = _rot(p_deg, hyaw, 0.)
                    # Adjust yaw around world Z so mug y-axis matches desired bias relative to -y'
                    cur_m = R_nom @ relR
                    # Desired mug y-axis horizontal azimuth: peg_ang + b_deg
                    des_az = peg_ang + math.radians(b_deg)
                    cur_az = math.atan2(cur_m[1, 1], cur_m[0, 1])
                    for flip in (0., math.pi):
                        dz_ang = (des_az + flip - cur_az + math.pi) % (2 * math.pi) - math.pi
                        Rg = Rotation.from_rotvec([0., 0., dz_ang]).as_matrix() @ R_nom
                        Rm = Rg @ relR
                        if Rm[2, 2] < 0.25:
                            continue
                        g_diff = float(np.linalg.norm(Rg.T @ np.array([0., 0., -1.]) - g_in_obs))
                        orient_cands.append((g_diff, Rg))
        else:
            # General models 0..13 (and model 14 on x-peg with -30 deg yaw bias)
            # 1) Pure world-Z yaw rotations from current Rg_obs (ZERO gravity-vector change -> zero carry slip!)
            cur_normal = Rg_obs @ relR[:, 1]
            cur_az = math.atan2(cur_normal[1], cur_normal[0])
            peg_az = math.atan2(outward[1], outward[0])
            ybias_list = (-30., -22., -36.) if m_id == 14 else (0., 14., -14., 24., -24.)
            for ybias in ybias_list:
                for sign in (1., -1.):
                    target_az = peg_az + (0. if sign > 0 else math.pi) + math.radians(ybias)
                    d_yaw = (target_az - cur_az + math.pi) % (2 * math.pi) - math.pi
                    Rg_z = Rotation.from_rotvec([0., 0., d_yaw]).as_matrix() @ Rg_obs
                    Rm_z = Rg_z @ relR
                    if Rm_z[2, 2] >= 0.25 and float(Rm_z[:, 2] @ supp_z) >= math.cos(math.radians(52.)):
                        orient_cands.append((0.0 + abs(ybias) * 1e-3, Rg_z))
            # 2) Full 3D peg-axis alignment + spin around peg_axis
            base_yaw = math.degrees(peg_ang)
            for byaw in (0., 180., -90., 90.):
                R0 = _rot(40. if m_id in (0, 1, 14) else 30., base_yaw + byaw, 0.)
                normal = R0 @ relR[:, 1]
                desired = peg_axis if np.dot(normal, peg_axis) >= 0 else -peg_axis
                cr = np.cross(normal, desired)
                s = float(np.linalg.norm(cr))
                c = float(np.clip(np.dot(normal, desired), -1., 1.))
                Rh_align = (Rotation.from_rotvec(cr / s * math.atan2(s, c)).as_matrix() @ R0) if s > 1e-9 else R0
                for spin_deg in (0., 15., -15., 30., -30., 45., -45.):
                    Rg = Rotation.from_rotvec(peg_axis * math.radians(spin_deg)).as_matrix() @ Rh_align
                    if m_id == 14:
                        Rg = Rotation.from_rotvec([0., 0., math.radians(-30.)]).as_matrix() @ Rg
                    Rm = Rg @ relR
                    if Rm[2, 2] < 0.25 or float(Rm[:, 2] @ supp_z) < math.cos(math.radians(52.)):
                        continue
                    g_diff = float(np.linalg.norm(Rg.T @ np.array([0., 0., -1.]) - g_in_obs))
                    orient_cands.append((0.05 + g_diff + abs(spin_deg) * 1e-3, Rg))

        orient_cands.sort(key=lambda item: item[0])
        # Deduplicate similar Rg matrices
        unique_Rg = []
        for _, Rg in orient_cands:
            if all(kin.rotation_error(Rg, u) > 6.0 for u in unique_Rg):
                unique_Rg.append(Rg)
            if len(unique_Rg) >= 22:
                break

        # v53: deep-support + low-gravity-tilt two-tier search.
        # Tier 1A: deep supports (22/18/15 mm) with minimal gravity-vector tilt (<=12 deg) to prevent carry slip.
        # Tier 1B: deep supports with higher tilt (>12 deg, sorted by smallest tilt).
        # Tier 2:  shallow fallback (12/10 mm) only if no free candidate peg supports a deep hang.
        deep_supports = (0.022, 0.018, 0.015) if Hm['tip_r'] > 0.075 else (0.018, 0.015, 0.013)
        fallback_supports = (0.012, 0.010) if Hm['tip_r'] > 0.075 else (0.010,)
        base_lower = 0.012 if m_id in (0, 1, 14) else 0.009
        sh_pos = np.array([-0.30 if arm == 'left' else 0.30, -0.45, 0.825])

        sc_base = copy.deepcopy(scene)
        sc_base.pop('release_sweep', None)
        sc_base['target'] = peg_name
        sc_travel = dict(sc_base, phase='travel')
        sc_ins = dict(sc_base, phase='insert')
        sc_seat_only = dict(sc_base, phase='seat')
        joints_base = {a: np.asarray(state[a + '_arm_joint_state'], float) for a in ('left', 'right')}

        def _check_segment_path(vstate_in, q_from, g_to, q_to, sc_check, pos_tol, rot_tol):
            """Validate actual Cartesian line_path first (matching move_pose), else joint segment."""
            ways, why = kin.line_path(arm, q_from, g_to, pos_tol=pos_tol, rot_tol_deg=rot_tol)
            if why is None and ways:
                vs = copy.deepcopy(vstate_in)
                a = np.asarray(q_from, float)
                ok = True
                for w in ways:
                    b = np.asarray(w, float)
                    n = max(1, math.ceil(float(np.max(np.abs(b - a))) / 0.15))
                    for i in range(1, n + 1):
                        step_q = (a + (b - a) * (i / n)).tolist()
                        if validate_motion(vs, {arm: step_q}, sc_check, commands):
                            ok = False
                            break
                        vs[arm + '_arm_joint_state'] = step_q
                    if not ok:
                        break
                    a = b
                if ok:
                    return 'line', vs
            vs_j = copy.deepcopy(vstate_in)
            if not validate_motion(vs_j, {arm: list(q_to)}, sc_check, commands):
                vs_j[arm + '_arm_joint_state'] = list(q_to)
                return 'joint', vs_j
            return None, None

        # Precompute reachable, travel-clear pre_tcp entries once per peg (shared across support depths).
        def _build_pre_entries(aims_subset):
            entries = []
            for aim in aims_subset:
                anchor = relt + relR @ aim
                for Rg in unique_Rg:
                    if Rg[2, 0] > 0.25:
                        continue
                    if time.monotonic() - started > max_seconds:
                        return entries, True
                    off = Rg @ anchor
                    for pre_off in (0.030, 0.046):
                        pre_r = Hm['tip_r'] + pre_off
                        pre_pt = np.array([hx, hy, Hm[level] + pre_off * TAN22]) + pre_r * outward
                        pre_tcp_c = pre_pt - off
                        wrist_pre = pre_tcp_c - kin.TCP_OFFSET * Rg[:, 0]
                        if np.linalg.norm(wrist_pre - sh_pos) > 0.585:
                            continue
                        if float(np.dot(Rg[:2, 0], pre_tcp_c[:2] - sh_pos[:2])) < -0.02:
                            continue
                        g_pre_c = np.eye(4); g_pre_c[:3, :3] = Rg; g_pre_c[:3, 3] = pre_tcp_c
                        ik_pre_c = kin.solve(arm, g_pre_c, q_init, pos_tol=0.003, rot_tol_deg=2.5)
                        if not ik_pre_c.ok or ik_pre_c.collides:
                            continue
                        gap_pre, _ = check_pose(state, dict(joints_base, **{arm: np.asarray(ik_pre_c.q, float)}), sc_travel, bases, commands)
                        if gap_pre >= 0:
                            g_new = Rg.T @ np.array([0., 0., -1.])
                            g_deg = math.degrees(math.acos(float(np.clip(np.dot(g_new, g_in_obs), -1.0, 1.0))))
                            entries.append((Rg, off, pre_tcp_c, ik_pre_c, g_deg))
                            break
            return entries, False

        pre_entries, timed_out_pre = _build_pre_entries(aim_points)
        if timed_out_pre:
            if fallback_deep_plan is not None:
                return fallback_deep_plan
            if fallback_peg_plan is not None:
                return fallback_peg_plan
            return done(False, 'hang candidate search time limit')

        low_tilt_entries = [e for e in pre_entries if e[4] <= 12.0]
        high_tilt_entries = [e for e in pre_entries if e[4] > 12.0]

        def _search_tier(tier_supports, entries):
            if not entries:
                return None, False
            best_plan = None
            best_deadline = None
            extra_checked = 0
            for support in tier_supports:
                r_depth = Hm['tip_r'] - support
                ins_pt = np.array([hx, hy, Hm[level] - support * TAN22]) + r_depth * outward
                for Rg, off, pre_tcp, ik_pre, g_deg in entries:
                    now_t = time.monotonic()
                    if now_t - started > max_seconds:
                        return best_plan, True
                    if best_plan is not None:
                        extra_checked += 1
                        if extra_checked > 6 or now_t > best_deadline:
                            return best_plan, False
                    stats['candidates'] += 1
                    ins_tcp = ins_pt - off
                    g_ins = np.eye(4); g_ins[:3, :3] = Rg; g_ins[:3, 3] = ins_tcp
                    ik_ins = kin.solve(arm, g_ins, ik_pre.q, pos_tol=0.003, rot_tol_deg=2.0)
                    if not ik_ins.ok or ik_ins.collides:
                        continue
                    stats['ik_pass'] += 1

                    joints_ins = dict(joints_base, **{arm: np.asarray(ik_ins.q, float)})
                    gap_ins, _ = check_pose(state, joints_ins, sc_ins, bases, commands)
                    if gap_ins < 0:
                        continue
                    stats['static_pass'] += 1

                    open_cmd = 0.45 if m_id in (0, 1, 14) else 1.0
                    seat_choice = None
                    for frac in (1.0, 0.7, 0.45):
                        descent = base_lower * frac
                        seat_tcp = ins_tcp - np.array([0., 0., descent])
                        g_seat = np.eye(4); g_seat[:3, :3] = Rg; g_seat[:3, 3] = seat_tcp
                        ik_seat = kin.solve(arm, g_seat, ik_ins.q, pos_tol=0.003, rot_tol_deg=2.0)
                        if not ik_seat.ok or ik_seat.collides:
                            continue
                        joints_seat = dict(joints_ins, **{arm: np.asarray(ik_seat.q, float)})
                        gap_s, _ = check_pose(state, joints_seat, sc_seat_only, bases, {**commands, arm: open_cmd})
                        if gap_s < 0:
                            continue
                        fk_s = kin.fk(arm, ik_seat.q)
                        Rs = fk_s[:3, :3] @ relR
                        ts = kin.tcp(fk_s) + fk_s[:3, :3] @ relt
                        rel_gap, _ = release_clearance(cad, Rs, ts, parts, peg_name, pad)
                        if rel_gap < 0:
                            continue
                        seat_choice = (seat_tcp, g_seat, ik_seat.q, descent, rel_gap)
                        break
                    if seat_choice is None:
                        continue
                    stats['release_pass'] += 1
                    seat_tcp, g_seat, q_seat, descent, rel_gap = seat_choice

                    def quick_path_min(q_start, q_end, sc_check):
                        q_s = np.asarray(q_start, float); q_e = np.asarray(q_end, float)
                        m_gap = float('inf')
                        for frac_c in (0.25, 0.5, 0.75):
                            jc = dict(joints_ins, **{arm: q_s + frac_c * (q_e - q_s)})
                            gc, _ = check_pose(state, jc, sc_check, bases, commands)
                            if gc < 0:
                                return gc
                            if gc < m_gap:
                                m_gap = gc
                        return m_gap

                    mid_ins_gap = quick_path_min(ik_pre.q, ik_ins.q, sc_ins)
                    if mid_ins_gap < 0:
                        continue
                    min_ins_gap = min(gap_ins, mid_ins_gap)
                    if quick_path_min(ik_ins.q, q_seat, sc_seat_only) < 0:
                        continue

                    v_pre = copy.deepcopy(state)
                    v_pre[arm + '_arm_joint_state'] = list(ik_pre.q)
                    ins_path, v_ins = _check_segment_path(v_pre, ik_pre.q, g_ins, ik_ins.q, sc_ins, 0.003, 2.0)
                    if ins_path is None:
                        continue
                    seat_path, _ = _check_segment_path(v_ins, ik_ins.q, g_seat, q_seat, sc_seat_only, 0.003, 2.0)
                    if seat_path is None:
                        continue

                    way_candidates = [
                        [],
                        [pre_tcp + 0.045 * outward],
                        [pre_tcp + np.array([0., 0., 0.035]) - 0.03 * yv],
                        [
                            np.array([pre_tcp[0] + 0.04 * outward[0], min(tcp_init[1], hy - 0.26), max(tcp_init[2], pre_tcp[2])]),
                            pre_tcp + 0.04 * outward,
                        ],
                        [
                            np.array([0.5 * (tcp_init[0] + pre_tcp[0]), min(tcp_init[1], hy - 0.24), max(tcp_init[2], pre_tcp[2] + 0.05)]),
                            pre_tcp + np.array([0., 0., 0.035]) - 0.03 * yv,
                        ],
                        [
                            np.array([tcp_init[0], min(tcp_init[1], hy - 0.28), max(tcp_init[2], 1.04)]),
                            np.array([pre_tcp[0], min(tcp_init[1], hy - 0.26), max(pre_tcp[2] + 0.05, 1.04)]),
                            pre_tcp + np.array([0., 0., 0.035]) - 0.03 * yv,
                        ],
                    ]
                    chosen_ways = None
                    for wlist in way_candidates:
                        vstate = copy.deepcopy(state)
                        valid_w = True
                        w_tcps = []
                        w_qs = []
                        q_prev = q_init
                        for wp in wlist:
                            gw = np.eye(4); gw[:3, :3] = Rg; gw[:3, 3] = wp
                            ik_w = kin.solve(arm, gw, q_prev, pos_tol=0.008, rot_tol_deg=4.0)
                            if not ik_w.ok or ik_w.collides:
                                valid_w = False; break
                            gw_gap, _ = check_pose(state, dict(joints_ins, **{arm: np.asarray(ik_w.q, float)}), sc_travel, bases, commands)
                            if gw_gap < 0 or quick_path_min(q_prev, ik_w.q, sc_travel) < 0:
                                valid_w = False; break
                            q_prev = ik_w.q
                            w_qs.append(ik_w.q)
                            w_tcps.append(wp.tolist())
                        if not valid_w or quick_path_min(q_prev, ik_pre.q, sc_travel) < 0:
                            continue
                        for q_w in w_qs:
                            if validate_motion(vstate, {arm: q_w}, sc_travel, commands):
                                valid_w = False; break
                            vstate[arm + '_arm_joint_state'] = list(q_w)
                        if not valid_w:
                            continue
                        if validate_motion(vstate, {arm: ik_pre.q}, sc_travel, commands):
                            continue
                        chosen_ways = w_tcps
                        break

                    if chosen_ways is None:
                        continue
                    stats['path_pass'] += 1
                    candidate_plan = done(
                        True,
                        'guarded hang plan found',
                        target=peg_name,
                        approach_tcps=chosen_ways,
                        pre_tcp=pre_tcp.tolist(),
                        ins_tcp=ins_tcp.tolist(),
                        seat_tcp=seat_tcp.tolist(),
                        ins_path=ins_path,
                        seat_path=seat_path,
                        R=Rg.tolist(),
                        support_mm=support * 1000.0,
                        descent_mm=descent * 1000.0,
                        release_margin_mm=rel_gap * 1000.0,
                        min_ins_gap_mm=min_ins_gap * 1000.0,
                        gravity_change=float(np.linalg.norm(Rg.T @ np.array([0., 0., -1.]) - g_in_obs)),
                        gravity_angle_deg=float(g_deg),
                    )
                    if ins_path == 'line' and min_ins_gap >= 0.0015:
                        return candidate_plan, False
                    score_cur = (1 if ins_path == 'line' else 0, support, -g_deg * 1e-4, min_ins_gap)
                    best_score = None if best_plan is None else (
                        1 if best_plan.get('ins_path') == 'line' else 0,
                        best_plan.get('support_mm', 0.0) / 1000.0,
                        -best_plan.get('gravity_angle_deg', 0.0) * 1e-4,
                        best_plan.get('min_ins_gap_mm', -1.0) / 1000.0,
                    )
                    if best_plan is None or score_cur > best_score:
                        best_plan = candidate_plan
                        if best_deadline is None:
                            best_deadline = time.monotonic() + 2.5
            return best_plan, False

        # Tier 1A: deep support with minimal gravity-vector tilt (<=12 deg) -> return immediately.
        deep_low_plan, timed_out = _search_tier(deep_supports, low_tilt_entries)
        if deep_low_plan is not None:
            return deep_low_plan
        if timed_out:
            if fallback_deep_plan is not None:
                return fallback_deep_plan
            if fallback_peg_plan is not None:
                return fallback_peg_plan
            return done(False, 'hang candidate search time limit')

        # Tier 1B: deep support with higher tilt (>12 deg); keep best across free pegs so another
        # free peg with a low-tilt deep hang can still win if enough time remains.
        if fallback_deep_plan is None:
            deep_hi_plan, timed_out = _search_tier(deep_supports, high_tilt_entries)
            if deep_hi_plan is not None:
                fallback_deep_plan = deep_hi_plan
                if time.monotonic() - started > max_seconds * 0.65:
                    return fallback_deep_plan
            elif timed_out:
                if fallback_peg_plan is not None:
                    return fallback_peg_plan
                return done(False, 'hang candidate search time limit')

        # v54: if primary aims found no deep plan on this peg and CAD outward handle-aperture aims exist,
        # try them to clear link7/link8 fingertips while preserving deep 15-22 mm support and full margins.
        if fallback_deep_plan is None and outward_aims and (time.monotonic() - started < max_seconds * 0.80):
            out_entries, timed_out_out = _build_pre_entries(outward_aims)
            if timed_out_out:
                if fallback_peg_plan is not None:
                    return fallback_peg_plan
                return done(False, 'hang candidate search time limit')
            out_low = [e for e in out_entries if e[4] <= 12.0]
            out_hi = [e for e in out_entries if e[4] > 12.0]
            out_plan, timed_out = _search_tier(deep_supports, out_low)
            if out_plan is not None:
                return out_plan
            if timed_out:
                if fallback_peg_plan is not None:
                    return fallback_peg_plan
                return done(False, 'hang candidate search time limit')
            out_hi_plan, timed_out = _search_tier(deep_supports, out_hi)
            if out_hi_plan is not None:
                fallback_deep_plan = out_hi_plan
                if time.monotonic() - started > max_seconds * 0.65:
                    return fallback_deep_plan
            elif timed_out:
                if fallback_peg_plan is not None:
                    return fallback_peg_plan
                return done(False, 'hang candidate search time limit')

        # Tier 2: shallow fallback (12/10 mm), preferring low-tilt first, only if no deep plan found yet.
        if fallback_deep_plan is None and fallback_peg_plan is None:
            fb_plan, timed_out = _search_tier(fallback_supports, low_tilt_entries)
            if fb_plan is None and not timed_out:
                fb_plan, timed_out = _search_tier(fallback_supports, high_tilt_entries)
            if fb_plan is not None:
                fallback_peg_plan = fb_plan
            elif timed_out:
                return done(False, 'hang candidate search time limit')

    if fallback_deep_plan is not None:
        return fallback_deep_plan
    if fallback_peg_plan is not None:
        return fallback_peg_plan

    return done(False, 'no guarded reachable hang candidate')
