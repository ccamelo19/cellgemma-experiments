# Collaborate on a blinded co-culture replay

**Can a model tell which partner a cell population encountered?** One informative dataset pairs the same population with two different partners and measures each population separately after co-culture. We can then compare forecasts made with the correct partner, the wrong partner and a partner held at its initial state.

## What would make a useful dataset?

| Information | Why it matters |
|---|---|
| A day-zero or matched monoculture RNA profile for each population | Both forecasts can start from measurements. |
| Separate follow-up profiles for both populations | Each direction of communication can be scored. |
| Donor and replicate relationships, timing, assay units and contact conditions | We can match samples, distinguish repeated measurements and choose appropriate controls. |
| Independent labels and replicate measurements where available | They help estimate uncertainty in cell identity and experimental variation. |

Human co-culture data are the priority for the CellGemma workflow. A study measuring just one population at follow-up can address a narrower question about that population. It cannot establish accuracy on both sides.

## What a collaboration would look like

1. **Agree on the question.** Choose the study, primary time point, comparison methods, exclusions and a meaningful improvement before examining outcomes. Check prior use across this fork and the [upstream study register](https://github.com/nminusonee/cellduo-replays/blob/main/BURN_TABLE.md).
2. **Separate prediction from evaluation.** A collaborator retains the follow-up profiles. The prediction side sees only initial profiles and agreed design information. Record the code revision, settings and prediction hashes before revealing measurements.
3. **Compare on the same panel.** Report full-panel error for each population, the differences from each control and sensitivity to individual donors. Report ties, failed runs and truncation alongside improvements.
4. **Review the result together.** A useful deliverable is a table of measured errors, a reproducible comparison and a clear account of where the method fails. A null result is informative.

[See the pilot results](RESULTS.md) · [Read the scoring protocol](../benchmarks/PROTOCOL.md)

## Start with the design

Send a short description to [the maintainer](https://github.com/ccamelo19) or propose a public study through a [pull request](https://github.com/ccamelo19/cellgemma-experiments/pulls) using the [study template](STUDY_TEMPLATE.md). Please keep individual-level data, identifiers, credentials and restricted files out of public GitHub posts. Any restricted analysis would need a separately agreed environment and permissions.

The current work concerns gene expression. It provides no validated basis for patient-level decisions or treatment selection.
