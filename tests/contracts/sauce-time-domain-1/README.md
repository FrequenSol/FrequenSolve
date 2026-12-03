Time-domain API contract snapshot from Sauce trunk.

These schemas pin the public Time block, including Radau3 as the default wave
scheme, explicit Newmark, Gauss4/6/8 and Radau5/7 selection, output schedules and source
configuration. Other schemas retain their existing snapshot.

The Time schema was refreshed from Sauce `rez` `ea58e6eaf` on 2026-11-05
to adopt `output`/`trace_output` `shard_samples` and `rate_operator` (receiver
traces only), the Radau3 method and `pml_frequency`. The fragment retains its
earlier snapshot.

The method definition follows the Sauce `rez` working tree at `d33fbabe4` on
2026-11-22, including the three- and four-stage collocation methods. The local contract
also covers fixed-step Gauss and Radau phase fitting with `f_0` or `fit_band`.

The snapshot also covers centered differences with `cfl`, optional solver
timestep selection, and named transient schedules for receiver groups,
wavefields, and ParaView outputs.

The spatial `regional` controls for centered waves follow the local Sauce `next` time contract, including the implicit neighborhood and per-element mesh export.
