# Responsible Use

This project measures public participation in local government in the
**aggregate**, from public records of open government meetings. The terms below
reflect the ethics statement in the paper and bound how the code and data may be
used.

## Data provenance and human-subjects status
All audio analyzed in the study consists of **public records of open government
meetings**, published by the cities on their official public channels; speakers
address a public body on the record. The research analyzes already-public
recordings and does not intervene with, interact with, or collect private
information from individuals. It was determined to be **not human-subjects
research** (IRB-exempt).

## What this instrument does — and does not — do
- It classifies each speaker's **institutional role** (elected official vs.
  member of the public) from audio.
- It does **not** observe, infer, or output speaker identity, name, demographic
  attributes (race, gender, age, …), or any linkage to voter files, property
  records, or other external databases. Speaker labels are de-identified
  (`SPEAKER_00`, `SPEAKER_01`, …).

## Intended use
Aggregate measurement of public participation and comparison of institutions
(e.g., floor-time share across cities and over time).

## Prohibited uses
Do **not** use this code or data to:
- identify, re-identify, profile, track, surveil, or re-contact individual
  speakers;
- infer demographic, political, or other personal attributes of individuals;
- link speakers to any external identity, voter, or property database;
- redistribute the raw meeting audio.

## Model and transfer caveats
Automated audio models can perform unevenly across accents, dialects, and
recording conditions. Accuracies are tied to a specific model version and should
be re-verified as models change. Transfer to populations or settings with
different speech patterns should be **validated, not assumed**.

Audio clips sent to the Google Gemini Files API for classification are retained
by that service for up to 48 hours and then automatically deleted, and are
accessible only to the uploading project; clips were not assembled into or
released as a derived voice database.
