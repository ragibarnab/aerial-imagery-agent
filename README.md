# Aerial Imagery Agent

A lightweight tool-augmented LLM agent and evaluation framework for aerial imagery analysis.

## Overview

This project explores the reliability, robustness, and computational efficiency of LLM agents that interact with computer vision models and deterministic computational tools.

The agent uses a YOLO oriented bounding box detector to analyze aerial imagery and LangGraph to orchestrate multi-step tool execution.

The primary objective is to investigate agent behavior through controlled experiments and automated evaluation, rather than optimize object detection performance.

## Architecture

The system consists of four main components:

- **LLM agent:** Claude Sonnet 4.6 for reasoning, planning, and tool selection.
- **Perception model:** YOLO11s-OBB for aerial object detection.
- **Shared object store:** Reference-based storage of intermediate computational results.
- **Evaluation framework:** Automated testing, performance measurement, and experimental analysis.

The agent follows an iterative execution loop:

User query → LLM → Tool execution → LLM → Final response

Intermediate detection results are stored internally and referenced through object keys, avoiding unnecessary serialization of large computational objects into the LLM context.

## Available Tools

| Tool | Description |
|---|---|
| `detect_objects` | Perform oriented bounding box object detection |
| `inspect_object` | Retrieve individual detection attributes |
| `get_metadata` | Retrieve image and model metadata |
| `slice_objects` | Select a subset of detections |
| `filter_objects_by_class` | Filter detections by object category |
| `filter_objects_by_confidence` | Filter detections by confidence score |

Tools are designed as composable operations that can produce new intermediate objects without modifying their source objects.

## Evaluation Framework

The evaluation harness supports:

- Automated test case execution
- Repeated independent trials
- Required tool execution checks
- Answer correctness and output format validation
- Tool failure diagnostics
- LLM and tool invocation counts
- Token consumption measurement
- End-to-end latency measurement
- JSON result persistence

The evaluation suite contains eight test cases covering basic detection, information retrieval, numerical reasoning, metadata retrieval, class filtering, compound filtering, empty result handling, and paraphrase robustness.

## Experimental Results

### Effect of Tool Documentation

A controlled experiment investigated whether explicit tool argument documentation improves agent reliability and computational efficiency.

Two configurations were evaluated across ten trials each.

| Metric | Baseline | Enhanced documentation |
|---|---:|---:|
| Task success rate | 100% | 100% |
| Tool invocation success rate | 75% | 100% |
| Mean tool calls | 4 | 3 |
| Mean LLM calls | 5 | 4 |
| Mean total tokens | 13,761.8 | 11,017.9 |
| Mean latency | 5.58 s | 8.03 s |

Enhanced tool documentation eliminated observed argument validation failures and reduced total token consumption by approximately 20%.

Despite improved computational efficiency, end-to-end latency increased in the measured runs. External API performance and sequential experiment ordering are potential confounding factors.

These results illustrate the importance of evaluating intermediate execution behavior alongside final answer correctness.

Additional analysis and visualizations are available in `evaluation/analysis.ipynb`.

## Usage

Run the evaluation suite:

    python3 evaluate.py

Evaluate a specific test case with execution tracing:

    python3 evaluate.py --cases 006 --trace

Conduct repeated trials and persist experimental results:

    python3 evaluate.py --cases 003 --trials 10 --output evaluation/results/experiment.json

An Anthropic API key, compatible Python environment, YOLO model weights, and DOTA128 imagery are required.

## Limitations

- Evaluation is limited to a small set of tasks and a single foundation model.
- Reference answers measure correctness relative to detector outputs, rather than image-level ground truth.
- Required tool checks do not fully capture execution order or argument correctness.
- End-to-end latency is sensitive to external API and computing infrastructure variability.

## Future Work

- Broader evaluation datasets and task distributions
- Cross-model comparisons
- Execution trajectory validation
- Evaluation of unsupported or ambiguous requests
- Analysis of computational tool delegation
