from dataclasses import replace

import frequensolve as fs


def policies(case):
    if case.dim == 2:
        baseline = fs.RayDiscovery(
            min_angle_deg=-59.0,
            max_angle_deg=59.0,
            initial_intervals=30,
            max_levels=1,
            max_gap_m=80.0,
            max_fan_rays=1025,
        )
        check = replace(
            baseline,
            initial_intervals=97,
            max_levels=5,
            max_gap_m=15.0,
            fold_levels=1,
            max_fan_rays=2049,
        )
    else:
        baseline = fs.RayDiscovery3D(
            min_cross_angle_deg=-30.0,
            max_cross_angle_deg=30.0,
            initial_intervals=10,
            cross_intervals=6,
            max_levels=1,
            max_gap_m=80.0,
            max_fan_rays=4097,
        )
        check = replace(
            baseline,
            initial_intervals=19,
            cross_intervals=11,
            max_levels=2,
            max_gap_m=48.0,
            fold_levels=1,
            max_fan_rays=13000,
        )
    return dict(
        baseline=baseline,
        focused=replace(baseline, fold_levels=4 if case.dim == 2 else 2),
        check=check,
    )
