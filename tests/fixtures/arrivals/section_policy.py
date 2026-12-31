from dataclasses import replace

import frequensolve as fs


def policies(case):
    if case.name == "guide":
        standard = fs.RayDiscovery(
            min_angle_deg=34.0,
            max_angle_deg=79.0,
            initial_intervals=45,
            max_gap_m=40.0,
            max_levels=3,
            fold_levels=1,
            max_fan_rays=1500,
            max_arrivals=10,
            max_crossings=4,
        )
        check = replace(standard, initial_intervals=97, max_gap_m=20.0, max_levels=4)
    elif case.name == "arid":
        standard = fs.RayDiscovery(
            min_angle_deg=30.0,
            max_angle_deg=150.0,
            initial_intervals=240,
            max_gap_m=45.0,
            max_levels=4,
            fold_levels=1,
            max_fan_rays=4200,
            max_arrivals=64,
            max_candidates=120,
            max_crossings=12,
        )
        check = replace(
            standard,
            initial_intervals=427,
            max_levels=5,
            max_gap_m=25.0,
            max_fan_rays=7800,
        )
    elif case.name == "salt":
        standard = fs.RayDiscovery(
            min_angle_deg=5.0,
            max_angle_deg=140.0,
            initial_intervals=161,
            max_gap_m=90.0,
            max_levels=5,
            fold_levels=2,
            max_fan_rays=2900,
            max_arrivals=12,
            max_crossings=4,
        )
        check = replace(
            standard,
            initial_intervals=317,
            max_levels=6,
            max_gap_m=45.0,
            max_fan_rays=5700,
        )
    else:
        standard = fs.RayDiscovery3D(
            launch_axis=1,
            section_axis=1,
            min_angle_deg=-32.0,
            max_angle_deg=32.0,
            min_cross_angle_deg=-50.0,
            max_cross_angle_deg=65.0,
            initial_intervals=14,
            cross_intervals=23,
            max_levels=2,
            fold_levels=1,
            max_gap_m=320.0,
            max_fan_rays=12100,
            max_arrivals=12,
            max_crossings=3,
        )
        check = replace(
            standard,
            initial_intervals=25,
            cross_intervals=39,
            max_levels=3,
            max_gap_m=220.0,
            max_fan_rays=120000,
        )
    return dict(
        single=replace(standard, max_crossings=1), expanded=standard, check=check
    )
