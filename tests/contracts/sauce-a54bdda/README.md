# Pinned Sauce input contracts

These JSON Schema files were initially copied from
`FrequenSol/Sauce@a54bdda81c98780fb4b805b92cf6df6c6e8bd29a` (`origin/main` on
2026-07-18). They provide offline consumer-contract fixtures for FrequenSolve
simulation and acquisition-v2 tests.

Source paths:

- `trunk/contracts/inputs/fs-simulation-1/schema.json`
- `trunk/contracts/inputs/fs-material-model-1/schema.json`
- `trunk/contracts/inputs/fs-output-config-1/schema.json`
- `trunk/contracts/inputs/fs-units-1/schema.json`
- `trunk/contracts/inputs/fs-acquisition-2/schema.json`
- `trunk/contracts/inputs/fs-coordinate-system-1/schema.json`
- `trunk/contracts/inputs/fs-acquisition-1/schema.json`
- `trunk/contracts/fragments/fs-common-defs.schema.json`

Refresh these fixtures only when FrequenSolve intentionally adopts newer Sauce
contracts. Keep the commit SHA and copied paths explicit so test results are
traceable to the accepted consumer schemas.

The material property fixture additionally adopts the `parameterized` property
alternative and its parameterized/hat/B-spline/mesh control definitions from
`FrequenSol/Sauce@e1fd719cb58747022c9a14412adc592c3c13e060`, at the same
`trunk/contracts/inputs/fs-material-model-1/schema.json` path. This focused
extension verifies the public `ParameterizedProperty` serializer without
adopting unrelated newer material representations. The producer reader is
`trunk/src/Model/Fields/parameterized.sm.f90`.

On 2026-11-05 `trunk/contracts/inputs/fs-acquisition-2/schema.json` and
`trunk/contracts/fragments/fs-common-defs.schema.json` were refreshed verbatim
from Sauce `rez` `ea58e6eaf66a814936831e2b1992451dbcd9084d`, matching the
`sauce-f533e6f` mirror (adds `higher_frequency_derivative_datasets` and the
`convolutionFilters` definition the acquisition schema references).

On 2026-12-14 `trunk/contracts/inputs/fs-coordinate-system-1/schema.json` was
refreshed verbatim from Sauce `00fd662096e4686eb46eb108df252a178185a216`
(branch `angular-control-units`; adds the `angle_units` key of angular
coordinate systems).

The `/properties/Solver/properties/mode` definition in
`trunk/contracts/inputs/fs-simulation-1/schema.json` comes from
`FrequenSol/Sauce@1c515442d6bc7ff1905ce5cd21a2e6b6defb585f`. This adopts the
`fast`, `robust` and `memory` presets for SDK exports in place of the retired
`fast-3` spelling.

The acquisition v1 and v2 schemas include the update from
`FrequenSol/Sauce@b625ba5dd87c60233ddebe55790c58846303d037` for
`kind="force"` and its compatibility alias `"vector"`, including force footprints.

The acquisition descriptions also reflect the 1 m default for plain 2D
`line_length`. Explicit lengths continue to set the line density.
