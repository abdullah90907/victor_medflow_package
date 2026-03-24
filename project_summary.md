# Project Summary for Professor Victor Sheng

## Title
**MedFlow-RL: Adaptive Decision Support for Dynamic Multi-Stage Diagnostic Scheduling**

## One-line idea
A health informatics decision-support prototype inspired by dynamic hybrid flow-shop scheduling, where an adaptive scheduler helps prioritize patients across triage, imaging, and specialist review under continuous arrivals and resource constraints.

## Why I built it
I was interested in the core idea behind dynamic scheduling under uncertainty, especially how a system can make better real-time decisions when new cases keep arriving and resources are limited. Your work on dynamic hybrid flow-shop scheduling made me think about how the same learning-based scheduling idea could be adapted to health informatics decision-support.

## What the prototype does
The simulator models a diagnostic center with:
- continuous new patient arrivals
- urgent and non-urgent cases
- multiple service stages
- parallel resources at each stage
- changing queue conditions

It compares:
- FCFS
- shortest-processing-time scheduling
- urgency-based scheduling
- a lightweight RL-based rule selector

## Main goal
To study whether an adaptive scheduler can improve patient flow and reduce delay, especially for urgent cases, under dynamic conditions.

## Metrics used
- average turnaround time
- average tardiness
- urgent-case average tardiness
- weighted tardiness
- resource utilization
- makespan

## Technical stack
- Python
- NumPy
- pandas
- matplotlib

## Research value
This is a compact but research-oriented prototype because it:
- translates a paper idea into a new domain
- keeps the real-time scheduling perspective
- connects machine learning with decision support
- fits health informatics, which aligns with your broader lab interests

## Honest scope
This is an initial simulation study, not a full ES-DRL replication. The current version uses lightweight Q-learning for adaptive rule selection and synthetic data, but it can be extended toward deeper RL, evolutionary guidance, and robustness experiments.
