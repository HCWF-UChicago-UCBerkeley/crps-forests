---
name: savio-parallel
description: >-
  How to run this project's code on the Savio cluster: Slurm job scripts,
  partitions, service-unit billing and debugging. Use when writing or changing
  an sbatch script, choosing a partition, or diagnosing a slow, stalled, or
  out-of-memory job.
---

# Running jobs on Savio

## Ground rules

- Don't run heavy work on a login node.
- **Don't submit jobs.** Give the user the exact `sbatch` commands and let them
  decide. `sbatch --test-only` is fine, as it submits nothing. Only if the user
  then explicitly tells you to submit a job may you do so.
- Service units (SUs) are shared. With each command, state the expected cost and
  the cap (cores x time limit x rate).
- After a failed job, say what went wrong and what a retry would cost.

## Choosing a partition

Rates in SUs per core-hour, from Research IT's scheduler configuration page as
of December 2026. Re-check before relying on them.

| Partition | Rate | Billed by | Memory per node | Cores |
|---|---|---|---|---|
| savio3 | 1.00 | whole node | 96 GB | 32 or 40 |
| savio2_htc | 1.20 | core | 128 GB or more | 12 |
| savio3_bigmem | 2.67 | whole node | 384 GB | 32 or 40 |
| savio3_htc | 2.67 | core | 384 GB | 40 |
| savio4_htc | 3.67 | core | 256 or 512 GB | 56 |

- Account `fc_tropical`, QoS `savio_normal`.
- Default to `savio3`. On whole-node partitions, keep every core busy, except in
  benchmarks that vary the number of cores on purpose.
- `savio3` mixes 32- and 40-core nodes, which affects both cost and timings. Use
  `--constraint=savio3_c40` when runs must be comparable.
- Charges follow elapsed time, not the time limit, and can be fractional.
- Compare options by cost per unit of work, not per hour: a more expensive node
  that fits more workers can cost the same and finish sooner.
- Partitions can be unavailable (e.g. reserved for maintenance). Check with
  `sbatch --test-only`, `sinfo`, `scontrol show reservation`. For example, 96
  `savio4` nodes are reserved for maintenance from 2026-12-21 to 2027-03-21.
- Docs:
  https://docs-research-it.berkeley.edu/services/high-performance-computing/user-guide/running-your-jobs/

## Writing a job script

- Echo the host and time first, then each stage, so a stall can be located. Savio
  nodes are prone to randomly not running code, which the user can resolve by an
  `scancel` followed by a resubmission.
- Get cores from `$SLURM_CPUS_ON_NODE`. **Never use `nproc`**: if
  `OMP_NUM_THREADS` is set, it reports that instead.
- If the script sizes its work by memory, get the memory (MB) from
  `$SLURM_MEM_PER_NODE`, or else `$SLURM_MEM_PER_CPU` times the cores, and fail
  if neither is set. Don't use `free`: it describes the node, not the job's
  allocation.
- Slurm copies the script at submission, but the job imports the working tree:
  don't edit, stash, or switch branches while it is queued or running.

## Reading the results

- `sacct -j <id> --format=JobID,State,Elapsed,NCPUS,NodeList,MaxRSS` gives the
  outcome; cost is cores x hours x rate.
- An empty log and almost no CPU time means a stall before our code ran. Check
  `scontrol show node` and `sinfo -R`, and resubmit with `--exclude=<node>`.
