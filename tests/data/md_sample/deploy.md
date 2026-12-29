---
title: Service deployment runbook
department: engineering
language: en
doc_type: runbook
version: 7
access_group: public
---
# Deploy steps

Merge to main, wait for the pipeline, then promote the build from staging to production with the release tool. Deploys are frozen on Fridays after 14:00.

# Rollback

Roll back by promoting the previous build; a rollback must finish within 15 minutes of the alert.

Table: Rollback targets
| Service | Max rollback time | Owner |
|---|---|---|
| api | 10 min | platform |
| web | 15 min | frontend |

# Secrets {access_group=engineering}

Production database credentials rotate every 30 days and are stored in the vault under prod/db.
