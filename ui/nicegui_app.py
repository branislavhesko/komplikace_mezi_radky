import base64
import hmac
import json
import logging
import os
import secrets
import sys
import tomllib
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cache
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Literal
from xml.etree.ElementTree import ParseError

from fastapi.responses import RedirectResponse
from nicegui import app, events, run, ui
from pyarrow import ArrowException
from pyarrow import parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from data.patient_records import (
    ANNOTATION_RE,
    DocumentRecord,
    REL_TIME_RE,
    parse_patient_parquet,
    parse_patient_xml,
    parse_relative_time,
)
from src.inference.xml_input import _parse_day_and_time, merge_document_text
from ui.cohort_stats import (
    COHORT_DIMENSIONS,
    CohortCase,
    DIMENSIONS_BY_KEY,
    METRIC_SPECS,
    filter_cohort_cases,
    format_comparison,
    load_cohort_cases,
    summarize_dimension,
)

if TYPE_CHECKING:
    from src.inference.inferencer import Inferencer
    from src.inference.remote import RemoteInferencer
    from src.inference.schema import InferenceResult

DATA_DIR = REPO_ROOT / "data"
SAVED_REVIEWS_DIR = REPO_ROOT / "outputs" / "saved_reviews"
CHECKPOINT = REPO_ROOT / "models" / "gemma2_spanner.pth"
# shortcut: single static password with no rate limit; upgrade to per-user hashed accounts before multi-user production
AUTH_PASS = os.environ.get("FNB_AUTH_PASS", "ACGT")


def verify_password(password: str) -> bool:
    return hmac.compare_digest(password, AUTH_PASS)
# host/port of `src.inference.server`; if it is reachable, all inference runs there.
INFERENCE_SERVER_CONFIG = Path(__file__).with_name("inference_server.toml")
REMOTE_REPORT_BATCH_SIZE = 16
LOGGER = logging.getLogger(__name__)
MODEL_LOAD_LOCK = Lock()
LOCAL_PREDICTION_LOCK = Lock()
DOCUMENT_TEXT_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere"
OPERATION_DOCUMENT_TYPE = "OPE.Protokol"
DAY0_COLOR = "#22d3ee"
CASE_TABLE_COLUMNS = "grid grid-cols-[minmax(7rem,1fr)_9rem_9rem] items-center gap-3"
CASE_ACTION_BUTTON_CLASSES = "fnb-box h-9 shrink-0 rounded-lg border px-3 text-xs font-semibold"
DIALOG_CLOSE_BUTTON_CLASSES = "border border-[#4d617e] bg-[#243042] font-semibold text-[#ebf1f9] hover:bg-[#3a4b64]"

PAGE_CSS = """
:root {
    --fnb-bg: #243042;
    --fnb-desktop-blue: #284a70;
    --fnb-desktop-cyan: #356d83;
    --fnb-sidebar: #2a374b;
    --fnb-surface: #314056;
    --fnb-surface-alt: #3a4b64;
    --fnb-border: #4d617e;
    --fnb-navy: #0b2265;
    --fnb-accent: #68b5f0;
    --fnb-text: #ebf1f9;
    --fnb-muted: #b3c3d9;
    --fnb-success: #4ade80;
    --fnb-warning: #fbbf24;
    --fnb-cyan: #22d3ee;
}

html, body, .q-layout, .q-page-container, .q-page, .nicegui-layout, .nicegui-content {
    background-color: var(--fnb-bg) !important;
    color: var(--fnb-text);
    font-family: "Helvetica Neue", Helvetica, Arial, system-ui, sans-serif;
}

.nicegui-content {
    padding: 0 !important;
    gap: 0 !important;
    min-height: 100vh;
    background-image: radial-gradient(
        ellipse at top right, var(--fnb-desktop-cyan), var(--fnb-desktop-blue) 42%, var(--fnb-bg) 95%
    );
}

html {
    scrollbar-gutter: stable;
}

.fnb-easter-logo {
    display: none;
    height: 1.5rem;
    width: auto;
    user-select: none;
    pointer-events: none;
    opacity: 0.45;
    filter: brightness(0) invert(1);
    transition: opacity 0.3s ease;
}
html.fnb-watermark .fnb-easter-logo {
    display: block;
}
html.light-mode.fnb-watermark .fnb-easter-logo {
    opacity: 0.4;
    filter: brightness(0);
}

/* UI fonts one step larger; report text uses its standard Tailwind size. */
body, .q-btn, .q-field, .q-notification { font-size: 0.875rem; }
.q-notification.review-success-toast {
    background-color: #243042 !important;
    border: 1px solid #4d617e;
    color: #ebf1f9 !important;
}
.review-success-toast .q-notification__icon {
    color: #86efac;
}
.text-\\[10px\\]:not(.document-scroll *) { font-size: 0.75rem !important; }
.text-\\[11px\\]:not(.document-scroll *) { font-size: 0.8125rem !important; }
.text-xs:not(.document-scroll *) { font-size: 0.875rem !important; line-height: 1.25rem !important; }
.text-sm:not(.document-scroll *) { font-size: 1rem !important; line-height: 1.5rem !important; }
.text-base:not(.document-scroll, .document-scroll *) { font-size: 1.125rem !important; line-height: 1.75rem !important; }
.text-lg:not(.document-scroll *) { font-size: 1.25rem !important; line-height: 1.75rem !important; }
.text-xl:not(.document-scroll *) { font-size: 1.4375rem !important; line-height: 2rem !important; }
.text-2xl:not(.document-scroll *) { font-size: 1.6875rem !important; line-height: 2.25rem !important; }
.text-3xl:not(.document-scroll *) { font-size: 2.0625rem !important; line-height: 2.5rem !important; }

.header-actions .q-btn, .patient-status {
    height: 2.25rem;
    min-height: 2.25rem;
    padding-block: 0;
}

:is(.header-actions .q-btn, .case-refresh-button) {
    background-color: transparent;
    border: 1px solid transparent;
    transition: background-color 150ms ease, border-color 150ms ease;
}

:is(.header-actions .q-btn, .case-refresh-button):enabled:not([aria-disabled="true"]):is(:hover, :focus-visible) {
    background-color: var(--fnb-surface-alt);
    border-color: var(--fnb-accent);
}

:is(.header-actions .q-btn, .case-refresh-button):focus-visible {
    outline: 2px solid var(--fnb-accent);
    outline-offset: 2px;
}

.case-support-card {
    min-height: 8rem;
}

.font-size-button[aria-disabled="true"] {
    cursor: default;
    opacity: 0.45;
}

.document-panel {
    height: clamp(24rem, 55dvh, 30rem);
}

.document-scroll {
    overflow-y: auto;
    scrollbar-gutter: stable;
}

@media (min-width: 1024px) and (min-height: 680px) {
    html {
        scrollbar-gutter: auto;
    }

    .nicegui-content {
        height: max(100dvh, 42.5rem);
        min-height: 0;
    }

    .case-list {
        min-height: 0;
        max-height: none;
    }
}

@media (min-width: 1024px) {
    .workspace-detail {
        grid-template-columns: minmax(0, 1fr) min(21rem, 42%);
        grid-template-rows: minmax(0, 1fr);
    }

    .document-panel {
        height: auto;
        min-height: clamp(18rem, 55dvh, 30rem);
        contain: size;
    }
}

.workspace-timeline {
    --timeline-point-top: .625rem;
    --timeline-icon-row-height: 2.75rem;
}

.timeline-lane { height: calc(6.125rem + var(--timeline-point-top) + var(--timeline-icon-row-height)); }
.timeline-lane-line { top: calc(.625rem + var(--timeline-point-top) + var(--timeline-icon-row-height) / 2); }
.timeline-point { top: var(--timeline-point-top); }
.timeline-icon-row { height: var(--timeline-icon-row-height); }

@media (min-width: 1024px) and (min-height: 560px) {
    html:has(.patient-workspace:not(.hidden)) {
        scrollbar-gutter: auto;
    }

    .nicegui-content:has(.patient-workspace:not(.hidden)) {
        --workspace-inset: clamp(.625rem, 1.6dvh, 1rem);
        height: 100dvh;
        min-height: 0;
    }

    .nicegui-content:has(.patient-workspace:not(.hidden)) > .app-main {
        padding: var(--workspace-inset);
    }

    .patient-workspace .document-panel {
        container: report / inline-size;
        min-height: 0;
        overflow-y: auto;
        padding: clamp(.75rem, 1.7dvh, 1.25rem);
    }

    .patient-workspace .document-body {
        min-height: 3rem;
    }

    .patient-workspace .prediction-panel {
        container: prediction / size;
        overflow-y: auto;
        gap: clamp(.5rem, 1.2dvh, 1rem);
        padding: clamp(.625rem, 1.55dvh, 1.25rem);
    }

    .nicegui-content:has(.patient-workspace:not(.hidden)) .wt-sidebar,
    .nicegui-content:has(.patient-workspace:not(.hidden)) .sidebar-navigation {
        gap: .5rem;
    }

    .nicegui-content:has(.patient-workspace:not(.hidden)) .wt-sidebar .case-support-card {
        min-height: 0;
        padding-block: .375rem;
        gap: .25rem;
    }

    .workspace-timeline {
        --timeline-point-top: clamp(4px, .75dvh, 10px);
        --timeline-icon-row-height: clamp(40px, 4.5dvh, 44px);
        padding: 0 var(--workspace-inset) var(--workspace-inset);
    }

    .workspace-timeline .timeline-marker-icon {
        max-width: var(--timeline-icon-row-height);
        max-height: var(--timeline-icon-row-height);
    }

    .workspace-timeline :is(.timeline-chart, .timeline-yaxis) {
        height: clamp(96px, 14dvh, 128px);
    }

    .timeline-yaxis .timeline-grade-label {
        font-size: clamp(10px, 1.45dvh, 13px) !important;
        line-height: 1;
    }

    .workspace-timeline .timeline-legend {
        position: absolute;
        z-index: 2;
        inset-block-start: 3.125rem;
        inset-inline-end: 1rem;
        width: min(42rem, calc(100% - 2rem));
        box-shadow: 0 .5rem 1.5rem rgb(0 0 0 / 30%);
    }
}

@container report (min-width: 26rem) {
    .document-panel .document-panel-header {
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(0, min(50%, 24rem));
    }
}

@container report (max-width: 44rem) {
    .document-panel .document-toolbar {
        width: 100%;
        padding: .5rem;
        gap: .25rem;
    }

    .document-panel .document-toolbar-heading {
        flex-wrap: wrap;
    }
}

@container prediction (max-height: 39rem) {
    .prediction-panel .prediction-summary { gap: .5rem; }
    .prediction-panel .prediction-verdict { padding-block: .375rem; }
    .prediction-panel .prediction-verdict .text-lg { font-size: 1rem !important; line-height: 1.25rem !important; }
    .prediction-panel .prediction-verdict .text-2xl { font-size: 1.375rem !important; line-height: 1.5rem !important; }
    .prediction-panel .probability-histograms { gap: .5rem; }
    .prediction-panel .probability-histogram { padding: .375rem; gap: .25rem; }
    .prediction-panel .probability-rows { gap: 0; }
    .prediction-panel .probability-histogram .probability-row { gap: .25rem; line-height: 1.0625rem !important; }
    .prediction-panel .grade-editor { padding: .5rem; gap: .375rem; }
    .prediction-panel .grade-editor-header { padding: .375rem; }
    .prediction-panel .grade-btn { min-height: 1.75rem; padding: .125rem; }
}

@container prediction (max-height: 39rem) and (min-width: 15rem) {
    .prediction-panel .probability-histograms {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .prediction-panel .probability-heading {
        min-height: 2.5rem;
    }
}

@container prediction (max-height: 39rem) and (min-width: 17.5rem) {
    .prediction-panel .grade-buttons {
        grid-template-columns: repeat(8, minmax(0, 1fr)) !important;
        gap: .25rem;
    }
}

.timeline-scroll {
    scrollbar-color: var(--fnb-border) var(--fnb-bg);
}

.fnb-box {
    transition: border-color 180ms ease, box-shadow 180ms ease;
}

.fnb-box:hover {
    border-color: rgba(104, 181, 240, 0.72) !important;
    box-shadow: 0 0 18px rgba(104, 181, 240, 0.18);
}

.timeline-point .q-focus-helper {
    opacity: 0 !important;
}

.timeline-point-main {
    width: calc(100% - 0.75rem);
}

.timeline-point[aria-pressed="true"] .timeline-point-main {
    margin-top: -0.375rem;
    padding-top: 0.375rem;
    background-color: var(--fnb-navy);
    box-shadow: inset 0 0 0 1px var(--fnb-accent);
}

.timeline-point[data-empty="true"][aria-pressed="true"] .timeline-point-main {
    background-color: var(--fnb-surface-alt);
    box-shadow: inset 0 0 0 1px var(--fnb-border);
}

.timeline-marker-icon {
    position: relative;
    transition: box-shadow 160ms ease;
}

.timeline-point:is(:hover, :focus-visible) .timeline-marker-icon {
    box-shadow: 0 0 0 5px color-mix(in srgb, var(--timeline-aura) 32%, transparent), 0 0 14px var(--timeline-aura) !important;
}

.step-btn {
    transition: border-color 180ms ease, box-shadow 180ms ease, background-color 180ms ease;
}

.step-btn:not([data-locked="true"]):hover {
    border-color: rgba(104, 181, 240, 0.72) !important;
    box-shadow: 0 0 14px rgba(104, 181, 240, 0.2);
    background-color: var(--fnb-surface-alt) !important;
}

.grade-btn {
    transition: transform 140ms ease, background-color 140ms ease, border-color 140ms ease, box-shadow 140ms ease, color 140ms ease;
}

.grade-btn:hover {
    border-color: var(--grade-color) !important;
    background-color: color-mix(in srgb, var(--grade-color) 38%, #1e293b) !important;
    color: #f8fafc !important;
    box-shadow: 0 0 14px color-mix(in srgb, var(--grade-color) 48%, transparent) !important;
    transform: translateY(-1px);
}

.q-tooltip {
    background-color: #131c2e !important;
    color: #ebf1f9 !important;
    border: 1px solid #68b5f0 !important;
    border-radius: 0.5rem !important;
    font-size: 0.875rem !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55) !important;
    opacity: 1 !important;
}

.q-field__control {
    background-color: var(--fnb-bg) !important;
    color: var(--fnb-text) !important;
    border-radius: 0.5rem !important;
}

.q-field__native, .q-field__input, .q-field__label {
    color: var(--fnb-text) !important;
}

.xml-upload.q-uploader {
    width: 100%;
    max-width: 100%;
    background: transparent;
}

.xml-upload .q-uploader__header {
    background: transparent;
    padding: 0;
}

.xml-upload-button {
    background-color: var(--fnb-surface-alt);
    border-color: var(--fnb-accent);
    color: var(--fnb-text);
}

.xml-upload-button .q-icon {
    color: var(--fnb-accent);
}

.xml-upload-button:is(:hover, :focus-visible) {
    background-color: var(--fnb-navy);
}

.xml-upload .q-uploader__list {
    display: none;
}

.xml-path-input input::placeholder {
    color: var(--fnb-muted);
    opacity: 0.72;
}

.timeline-dragging, .timeline-dragging * {
    cursor: grabbing !important;
}

.timeline-track {
    overflow: clip;
}

[data-timeline-hidden] {
    visibility: hidden;
}

.prediction-chart svg text {
    fill: currentColor;
}

.timeline-chart svg text {
    font-size: 0.8125rem !important;
}

html[data-wt-timeline-line="case"] .timeline-chart svg path[stroke-width="3"]:not([stroke-dasharray]),
html[data-wt-timeline-line="reports"] .timeline-chart svg path[stroke-width="2.5"][stroke-dasharray] {
    filter: drop-shadow(0 0 4px rgba(235, 241, 249, 0.72));
    animation: wt-timeline-line-pulse 2.2s ease-in-out infinite;
}

@keyframes wt-timeline-line-pulse {
    0%, 100% { filter: drop-shadow(0 0 2px rgba(235, 241, 249, 0.45)); }
    50% { filter: drop-shadow(0 0 6px #ebf1f9) brightness(1.55); }
}

@media (prefers-reduced-motion: reduce) {
    html[data-wt-timeline-line] .timeline-chart svg path {
        animation: none !important;
    }
}

.document-highlight--predicted {
    background-color: rgba(251, 191, 36, 0.25);
    --highlight-underline: #f59e0b;
    --highlight-line-style: solid;
    color: #fef3c7 !important;
}

.wt-document-step [data-wt-target="document"] .document-highlight--predicted {
    background-color: color-mix(in srgb, var(--fnb-warning) 36%, transparent);
    box-shadow: 0 0 0 1px var(--fnb-warning), 0 0 6px color-mix(in srgb, var(--fnb-warning) 55%, transparent);
    animation: wt-highlight-aura 2.4s ease-in-out infinite;
}

@keyframes wt-highlight-aura {
    0%, 100% {
        box-shadow: 0 0 0 1px var(--fnb-warning), 0 0 5px color-mix(in srgb, var(--fnb-warning) 45%, transparent);
    }
    50% {
        box-shadow: 0 0 0 2px var(--fnb-warning), 0 0 12px 2px color-mix(in srgb, var(--fnb-warning) 75%, transparent);
    }
}

@media (prefers-reduced-motion: reduce) {
    .wt-document-step [data-wt-target="document"] .document-highlight--predicted,
    .wt-document-step .wt-click-ring,
    .wt-document-step .wt-click-pill {
        animation: none;
    }
}

.document-highlight--manual {
    background-color: rgba(104, 181, 240, 0.26);
    --highlight-underline: #68b5f0;
    --highlight-line-style: dashed;
    color: #e0f2fe !important;
}

.document-content mark {
    text-decoration: underline;
    text-decoration-color: var(--highlight-underline);
    text-decoration-style: var(--highlight-line-style);
    text-decoration-thickness: 0.12em;
    text-underline-offset: 0.16em;
    border-radius: 0.2em;
    padding: 0 2px;
    box-decoration-break: clone;
    cursor: context-menu;
}

.document-highlight-menu {
    position: fixed;
    inset: 0 auto auto 0;
    margin: 0;
    padding: 0.25rem;
    border: 1px solid #68b5f0;
    border-radius: 0.5rem;
    background: #131c2e;
    color: #ebf1f9;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
}

.document-highlight-menu:popover-open {
    display: flex;
    gap: 0.25rem;
}

.document-highlight-menu button {
    padding: 0.25rem 0.6rem;
    border-radius: 0.25rem;
    font-size: 1rem;
    cursor: pointer;
    color: #ebf1f9;
}

.document-highlight-menu button:hover {
    background: #243042;
}

.document-highlight-menu button:first-child {
    color: #f87171;
}

.wt-overlay-root {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 4000;
}

.wt-mask {
    position: fixed;
    background: rgba(3, 6, 14, 0.88);
    backdrop-filter: blur(2.5px);
    pointer-events: auto;
    z-index: 4000;
    transition: top 180ms ease, left 180ms ease, width 180ms ease, height 180ms ease;
}

.q-dialog__backdrop {
    background: rgba(3, 6, 14, 0.82) !important;
    backdrop-filter: blur(2px);
}

.nicegui-error-popup {
    background-color: #1b273b !important;
    color: #ebf1f9 !important;
    border: 1px solid #68b5f0 !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.6) !important;
}

#popup {
    display: none !important;
}

[data-fnb-server-pill], [data-fnb-ai-pill] {
    width: 5.5rem;
    justify-content: center;
}

[data-fnb-server-pill][data-offline="true"] {
    background-color: rgba(239, 68, 68, 0.18) !important;
    border-color: rgba(248, 113, 113, 0.55) !important;
    color: #f87171 !important;
}

.wt-spotlight-ring {
    position: fixed;
    pointer-events: none;
    z-index: 4200;
    border-radius: 12px;
    border: 2px solid #68b5f0;
    animation: wt-ambient-pulse 2.2s ease-in-out infinite;
    transition: top 180ms ease, left 180ms ease, width 180ms ease, height 180ms ease;
}

@keyframes wt-ambient-pulse {
    0%, 100% {
        box-shadow: 0 0 0 3px rgba(104, 181, 240, 0.28), 0 0 22px rgba(104, 181, 240, 0.45);
    }
    50% {
        box-shadow: 0 0 0 6px rgba(34, 211, 238, 0.42), 0 0 38px rgba(104, 181, 240, 0.75);
    }
}

.wt-sidebar {
    transition: width 220ms ease;
}

.wt-sidebar-active {
    position: relative;
    z-index: 4100;
}

.wt-popover {
    position: fixed;
    z-index: 4300;
    width: min(26rem, calc(100vw - 2rem));
    max-height: calc(100dvh - 2rem);
    overflow-y: auto;
    flex-wrap: nowrap;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.65), 0 0 24px rgba(104, 181, 240, 0.28);
    transition: top 180ms ease, left 180ms ease;
}

.wt-popover > * {
    flex-shrink: 0;
}

@media (max-height: 480px) {
    .wt-popover {
        max-height: 50dvh;
    }
}

.wt-click-ring {
    position: fixed;
    pointer-events: none;
    z-index: 4250;
    border-radius: 10px;
    border: 2px solid #22d3ee;
    animation: wt-click-pulse 1.3s ease-in-out infinite;
}

.wt-click-pill {
    position: fixed;
    pointer-events: none;
    z-index: 4260;
    align-items: center;
    padding: 0.2rem 0.65rem;
    border-radius: 9999px;
    background: #22d3ee;
    color: #0b1220;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 0.01em;
    white-space: nowrap;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.55), 0 0 16px rgba(34, 211, 238, 0.65);
    animation: wt-pill-bounce 1.3s ease-in-out infinite;
}

@keyframes wt-click-pulse {
    0%, 100% {
        box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.45), 0 0 18px rgba(34, 211, 238, 0.7);
    }
    50% {
        box-shadow: 0 0 0 6px rgba(34, 211, 238, 0.15), 0 0 28px rgba(34, 211, 238, 0.95);
    }
}

@keyframes wt-pill-bounce {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-4px); }
}

.wt-alt-ring {
    position: fixed;
    pointer-events: none;
    z-index: 4240;
    border-radius: 10px;
    border: 2px dashed #fbbf24;
    box-shadow: 0 0 14px rgba(251, 191, 36, 0.35);
}

.wt-alt-pill {
    position: fixed;
    pointer-events: none;
    z-index: 4255;
    align-items: center;
    padding: 0.18rem 0.6rem;
    border-radius: 9999px;
    background: #1b273b;
    border: 1.5px dashed #fbbf24;
    color: #fde68a;
    font-size: 0.72rem;
    font-weight: 700;
    white-space: nowrap;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.5);
}

/* Light mode theme overrides */
html.light-mode {
    --fnb-bg: #eef2f7;
    --fnb-desktop-blue: #d2e2f9;
    --fnb-desktop-cyan: #b6def2;
    --fnb-sidebar: #e2e8f0;
    --fnb-surface: #ffffff;
    --fnb-surface-alt: #f1f5f9;
    --fnb-border: #cbd5e1;
    --fnb-navy: #dbeafe;
    --fnb-accent: #0284c7;
    --fnb-text: #0f172a;
    --fnb-muted: #475569;
    --fnb-success: #16a34a;
    --fnb-warning: #d97706;
    --fnb-cyan: #0891b2;
}

html.light-mode .bg-\\[\\#314056\\],
html.light-mode .bg-\\[\\#314056\\]\\/80,
html.light-mode .bg-\\[\\#1b273b\\] {
    background-color: #ffffff !important;
}

html.light-mode .bg-\\[\\#2a374b\\] {
    background-color: #e8eef6 !important;
}

html.light-mode .bg-\\[\\#243042\\],
html.light-mode .bg-\\[\\#243042\\]\\/50,
html.light-mode .bg-\\[\\#243042\\]\\/60,
html.light-mode .bg-\\[\\#243042\\]\\/75,
html.light-mode .bg-\\[\\#243042\\]\\/80,
html.light-mode .bg-\\[\\#1e293b\\]\\/90 {
    background-color: #f8fafc !important;
}

html.light-mode .bg-\\[\\#3a4b64\\],
html.light-mode .hover\\:bg-\\[\\#3a4b64\\]:hover {
    background-color: #e2e8f0 !important;
}

html.light-mode .bg-\\[\\#0b2265\\],
html.light-mode .bg-\\[\\#0b2265\\]\\/80,
html.light-mode .bg-\\[\\#0b2265\\]\\/65 {
    background-color: #dbeafe !important;
}

html.light-mode .from-\\[\\#314056\\] {
    --tw-gradient-from: #ffffff !important;
}

html.light-mode .to-\\[\\#243042\\] {
    --tw-gradient-to: #f1f5f9 !important;
}

html.light-mode .text-\\[\\#ebf1f9\\] {
    color: #0f172a !important;
}

html.light-mode .text-\\[\\#b3c3d9\\],
html.light-mode .text-\\[\\#8796ab\\] {
    color: #475569 !important;
}

html.light-mode .text-\\[\\#68b5f0\\] {
    color: #0284c7 !important;
}

html.light-mode .text-\\[\\#4ade80\\] {
    color: #15803d !important;
}

html.light-mode .text-emerald-300 {
    color: #059669 !important;
}

html.light-mode .text-amber-300 {
    color: #92400e !important;
}

html.light-mode [data-wt-target="save-btn"]:not([data-locked="true"]) {
    color: #065f46 !important;
    border-color: rgba(5, 150, 105, 0.45) !important;
}

html.light-mode .border-\\[\\#4d617e\\],
html.light-mode .border-\\[\\#4d617e\\]\\/60,
html.light-mode .border-\\[\\#4d617e\\]\\/70 {
    border-color: #cbd5e1 !important;
}

html.light-mode .document-highlight--predicted {
    background-color: rgba(251, 191, 36, 0.35);
    color: #78350f !important;
}

html.light-mode .document-highlight--manual {
    background-color: rgba(56, 189, 248, 0.28);
    color: #0c4a6e !important;
}

html.light-mode .q-tooltip,
html.light-mode .nicegui-error-popup {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border-color: #0284c7 !important;
}

html.light-mode .timeline-chart svg > rect:first-of-type {
    fill: #f8fafc !important;
}

html.light-mode .timeline-yaxis {
    background-color: #f8fafc !important;
}

html.light-mode .cohort-chart svg text {
    fill: #0f172a !important;
}
"""

TIMELINE_PAN_JS = Path(__file__).with_name("timeline_pan.js").read_text(encoding="utf-8")
DOCUMENT_HIGHLIGHTS_JS = Path(__file__).with_name("document_highlights.js").read_text(encoding="utf-8")
FONT_SCALE_JS = Path(__file__).with_name("font_scale.js").read_text(encoding="utf-8")
WALKTHROUGH_JS = Path(__file__).with_name("walkthrough.js").read_text(encoding="utf-8")
I18N_JS = Path(__file__).with_name("i18n.js").read_text(encoding="utf-8")
FN_BRNO_LOGO_PATH = Path(__file__).with_name("fn_brno_logo.png")
FN_BRNO_LOGO_DATA_URI = (
    "data:image/png;base64," + base64.b64encode(FN_BRNO_LOGO_PATH.read_bytes()).decode("ascii")
    if FN_BRNO_LOGO_PATH.is_file()
    else ""
)
DOCUMENT_TYPES = {
    OPERATION_DOCUMENT_TYPE: ("healing", "Operace"),
    "INP.ZaverecnaZprava": ("assignment_turned_in", "Závěr. zpráva"),
    "INP.Epikriza": ("medical_services", "Epikríza"),
    "INP.PrijmaciZprava": ("login", "Příjem"),
    "INP.HospZprava": ("local_hospital", "Hospitalizace"),
    "AMB.Zaznam": ("edit_note", "Ambulance"),
    "AMB.Karta": ("folder_shared", "Amb. karta"),
    "PAC.Anamneza": ("history", "Anamnéza"),
    "PAC.Alergie": ("warning_amber", "Alergie"),
    "RIS.Nalez": ("image_search", "Nález"),
    "RIS.Zadanka": ("request_page", "Žádanka RIS"),
    "RIS.Vysetreni": ("camera_alt", "Vyšetření"),
    "LAB.Metoda": ("science", "Laboratoř"),
    "LAB.Zadanka": ("assignment", "Žádanka lab."),
    "RCP.Lek": ("medication", "Lék"),
    "RCP.Hlavicka": ("receipt", "Recept"),
}
TIMELINE_POINT_WIDTH_REM = 7.5
CHART_BACKGROUND = "#243042"
CHART_HEIGHT_CLASSES = "h-28 sm:h-32"
CHART_VERTICAL_PADDING = 14
DINDO_GRADES = ("0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V")
DINDO_MODEL_CLASSES = ("NO ISSUE", *DINDO_GRADES[1:])
DINDO_MAX_SCORE = len(DINDO_GRADES) - 1
DINDO_GRADE_FORMATTER = f'value => {json.dumps(DINDO_GRADES)}[value] ?? ""'
DINDO_COLORS = [
    "#4ade80", "#86efac", "#a3e635", "#facc15",
    "#fb923c", "#f97316", "#f87171", "#ef4444",
]
IMPROVEMENT_LABELS = {
    "no improvement": "Beze změny",
    "better": "Zlepšení",
    "worse": "Zhoršení",
}
# Text color of the timeline marker; "no improvement" has no marker.
IMPROVEMENT_MARKERS = {
    "better": "#4ade80",
    "worse": "#f87171",
}


@dataclass
class CaseItem:
    case_id: str
    kind: Literal["parquet", "xml_dir", "xml_upload"]
    source_label: str
    path: Path | None = None
    last_report_at: str = "—"


@dataclass
class TimelineDocument:
    record: DocumentRecord
    score: int | None = None
    class_probs: dict[str, float] = field(default_factory=dict)
    predicted_spans: tuple[tuple[int, int, float], ...] = ()
    manual_spans: list[tuple[int, int]] = field(default_factory=list)
    removed_spans: list[tuple[int, int]] = field(default_factory=list)
    predicted_improvement: str | None = None
    is_analyzing: bool = False
    highlight_undo: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = field(default_factory=list)
    highlight_redo: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = field(default_factory=list)

    def set_prediction(self, result: "InferenceResult", spans: tuple[tuple[int, int, float], ...]) -> None:
        grade = result.predicted_class
        self.score = DINDO_MODEL_CLASSES.index(grade) if grade is not None else None
        self.class_probs = result.class_probs
        self.predicted_spans = spans
        self.predicted_improvement = result.predicted_improvement

    @property
    def spans(self) -> tuple[tuple[int, int, float | None], ...]:
        if not self.manual_spans and not self.removed_spans:
            return self.predicted_spans
        visible: list[tuple[int, int, float | None]] = [(start, end, None) for start, end in self.manual_spans]
        exclusions = sorted([*self.manual_spans, *self.removed_spans])
        for start, end, probability in self.predicted_spans:
            for excluded_start, excluded_end in exclusions:
                if excluded_start >= end or start >= end:
                    break
                if excluded_end <= start:
                    continue
                if start < excluded_start:
                    visible.append((start, excluded_start, probability))
                start = excluded_end
            if start < end:
                visible.append((start, end, probability))
        return tuple(sorted(visible))

    def add_highlight(self, start: int, end: int) -> bool:
        return self._set_highlights(merge_highlight_ranges([*self.manual_spans, (start, end)]), self.removed_spans)

    def remove_highlight(self, start: int, end: int) -> bool:
        if not any((start, end) == span[:2] for span in self.spans):
            return False
        manual = [span for span in self.manual_spans if span != (start, end)]
        removed = merge_highlight_ranges([*self.removed_spans, (start, end)])
        return self._set_highlights(manual, removed)

    def _set_highlights(self, manual: list[tuple[int, int]], removed: list[tuple[int, int]]) -> bool:
        if (manual, removed) == (self.manual_spans, self.removed_spans):
            return False
        self.highlight_undo.append((self.manual_spans, self.removed_spans))
        self.highlight_redo.clear()
        self.manual_spans, self.removed_spans = manual, removed
        return True

    def restore_highlight_edit(self, *, redo: bool) -> bool:
        source, destination = (self.highlight_redo, self.highlight_undo) if redo else (self.highlight_undo, self.highlight_redo)
        if not source:
            return False
        destination.append((self.manual_spans, self.removed_spans))
        self.manual_spans, self.removed_spans = source.pop()
        return True


HighlightRanges = tuple[tuple[int, int], ...]
HighlightOperation = Literal["add", "remove"]


@dataclass(frozen=True)
class ReviewEdits:
    manual_case_score: int | None
    highlights: tuple[tuple[HighlightRanges, HighlightRanges], ...]
    case_ai_score: int | None
    report_scores: tuple[int | None, ...]


@dataclass
class TimelinePatient:
    case_id: str
    source_documents: Sequence[DocumentRecord | Path]
    source_kind: Literal["server", "xml"] = "server"
    documents: list[TimelineDocument] = field(default_factory=list)
    inference_state: Literal["waiting_for_operation", "paused", "running"] = "running"
    pending_from: int | None = None
    case_class_probs: dict[str, float] = field(default_factory=dict)
    manual_case_score: int | None = None
    initial_report_index: int = -1
    pending_local_reports: list[int] = field(default_factory=list)
    case_ai_score: int | None = None
    is_demo: bool = False
    review_baseline: ReviewEdits | None = None

    def review_edits(self) -> ReviewEdits:
        baseline = self.review_baseline
        previous_scores = baseline.report_scores if baseline is not None else (None,) * len(self.documents)
        case_score = self.case_ai_score
        if case_score is None and baseline is not None:
            case_score = baseline.case_ai_score
        return ReviewEdits(
            self.manual_case_score,
            tuple((tuple(entry.manual_spans), tuple(entry.removed_spans)) for entry in self.documents),
            case_score,
            tuple(entry.score if entry.score is not None else previous for entry, previous in zip(self.documents, previous_scores, strict=True)),
        )

    def has_review_changes(self) -> bool:
        return self.review_baseline is not None and self.review_edits() != self.review_baseline

    def restore_manual_edits(self) -> None:
        saved = self.review_baseline
        if saved is None:
            return
        self.manual_case_score = saved.manual_case_score
        for entry, (manual, removed) in zip(self.documents, saved.highlights, strict=True):
            entry.manual_spans = list(manual)
            entry.removed_spans = list(removed)
            entry.highlight_undo.clear()
            entry.highlight_redo.clear()

    def set_case_prediction(self, result: "InferenceResult") -> None:
        # The model chooses the grade before rounding the displayed probabilities.
        grade = result.predicted_class
        self.case_ai_score = DINDO_MODEL_CLASSES.index(grade) if grade is not None else None
        self.case_class_probs = result.class_probs

    @property
    def inference_paused(self) -> bool:
        return self.inference_state != "running"


@dataclass
class TimelinePoint:
    button: ui.button
    icon: ui.icon
    caption: ui.label
    span_badge: ui.element
    span_count: ui.label
    improvement: ui.label
    spinner: ui.spinner


@dataclass(frozen=True)
class WalkthroughTask:
    key: str
    label: str
    required: bool = True


@dataclass(frozen=True)
class WalkthroughStep:
    id: str
    stage: Literal[1, 2, 3, 4]
    short_title: str
    title: str
    description: str
    target_selector: str
    placement: Literal["bottom", "top", "right"] = "bottom"
    tasks: tuple[WalkthroughTask, ...] = ()
    click_selector: str | None = None
    click_label: str = "Klikněte zde"
    alt_click_selector: str | None = None
    alt_click_label: str = "Nebo volitelně"
    demo_case_id: str | None = None
    timeline_line: Literal["case", "reports"] | None = None


@dataclass(frozen=True)
class DemoCase:
    summary: str
    document_index: int
    grade_changes: tuple[tuple[int, str], ...]


DEMO_CASES = {
    "SYN-0448": DemoCase("Delší průběh se dvěma operacemi", 37, ((6, "II"), (7, "IVb"))),
    "SYN-448-split": DemoCase("Stejný případ pouze do D+6", 21, ((6, "II"),)),
}


def build_walkthrough_steps(
    mode: Literal["demo", "real"], *, include_highlights: bool = True,
) -> list[WalkthroughStep]:
    """Ordered mission steps from data selection (step 1) through saving changes (step 3)."""
    load_step = WalkthroughStep(
        id="load_case",
        stage=1,
        short_title="Vybrat pacienta",
        title="Výběr reálného pacienta",
        description=(
            "Klikněte na řádek pacienta v seznamu (lze filtrovat podle ID) "
            "nebo nahrajte vlastní XML soubor ve spodní kartě."
        ),
        target_selector='[data-wt-target="case-picker"]',
        placement="bottom",
        tasks=(WalkthroughTask("load_case", "Načíst pacienta ze seznamu nebo nahrát XML", required=True),),
        click_selector='column:[data-wt-click="case-row"]',
        click_label="Vyberte libovolného pacienta",
        alt_click_selector='[data-wt-click="xml-upload-btn"]',
        alt_click_label="Volitelně: vlastní XML",
    )
    grade_task = WalkthroughTask(
        "grade_change",
        "Vyzkoušet ruční stupeň Clavien–Dindo" if mode == "demo" else "Ručně změnit výsledný stupeň (pokud se váš závěr liší od AI)",
        required=mode == "demo",
    )
    highlight_add = WalkthroughStep(
        id="highlight_add",
        stage=2,
        short_title="Přidat zvýraznění",
        title="Přidat zvýraznění",
        description=(
            "Označte část textu a klikněte pravým tlačítkem přímo do výběru. "
            "Vlastní zvýraznění se zobrazí modře. Šipkami v panelu můžete změnu vrátit nebo zopakovat."
        ),
        target_selector='[data-wt-target="document"]',
        placement="right",
        tasks=(WalkthroughTask("highlight_add", "Přidat vlastní zvýraznění"),),
    )
    highlight_remove = replace(
        highlight_add,
        id="highlight_remove",
        short_title="Odebrat zvýraznění",
        title="Odebrat zvýraznění",
        description="Klikněte pravým tlačítkem na zvýrazněný úsek a potvrďte tlačítkem „Odebrat“.",
        tasks=(WalkthroughTask("highlight_remove", "Potvrdit odebrání zvýrazněného úseku"),),
        click_selector='[data-wt-target="document"] mark[data-span-start]',
        click_label="Klikněte sem pravým tlačítkem",
    )

    steps = [
        load_step,
        WalkthroughStep(
            id="timeline",
            stage=2,
            short_title="Časová osa & graf",
            title="Časová osa a vývoj skóre",
            description=(
                "Graf ukazuje vývoj predikovaného stupně Clavien–Dindo napříč hospitalizací. "
                "Tyrkysový bod označuje den operace (D+0), žluté štítky počet důležitých pasáží. "
                "Otevřete označenou epikrízu nebo jinou označenou zprávu, pokud epikríza v případu chybí."
            ),
            target_selector='[data-wt-target="timeline"]',
            placement="top",
            tasks=(WalkthroughTask("timeline_click", "Otevřít označenou zprávu na časové ose", required=True),),
            click_selector='[data-wt-click="timeline-report"]',
            click_label="Otevřete tuto zprávu",
        ),
        WalkthroughStep(
            id="prediction",
            stage=2,
            short_title="AI predikce",
            title="Predikce komplikace",
            description=(
                "Nahoře vidíte výslednou třídu Clavien–Dindo pro celý případ. Níže porovnáte rozdělení "
                "pravděpodobností pro aktuálně zobrazenou zprávu i celý případ dohromady."
            ),
            target_selector='[data-wt-target="prediction"]',
            placement="bottom",
            tasks=(),
        ),
        WalkthroughStep(
            id="grade_editor",
            stage=2,
            short_title="Ruční změna stupně",
            title="Ruční změna klasifikace",
            description=(
                "Zde můžete přepsat výsledný stupeň Clavien–Dindo pro celý případ podle klinického úsudku. "
                "Tlačítkem Reset se kdykoli vrátíte zpět k predikci AI."
            ),
            target_selector='[data-wt-target="grade-editor"]',
            placement="top",
            tasks=(grade_task,),
            click_selector='[data-wt-click="grade-buttons"]',
            click_label="Zvolte stupeň zde",
        ),
        WalkthroughStep(
            id="save_changes",
            stage=3,
            short_title="Uložit změny",
            title="Uložení výsledku",
            description="Po potvrzení se uloží klasifikace a anotace případu.",
            target_selector='[data-wt-target="save-btn"]',
            placement="right",
            tasks=(WalkthroughTask("save_review", "Kliknout na „3. Uložit změny“", required=True),),
            click_selector='[data-wt-target="save-btn"]',
            click_label="Klikněte pro uložení",
        ),
    ]
    if mode == "real":
        return [*steps[:2], highlight_add, highlight_remove, *steps[2:]] if include_highlights else steps

    _, timeline, _, grade, save = steps
    cohorts_step = WalkthroughStep(
        id="cohorts",
        stage=4,
        short_title="Srovnání metod (CDC)",
        title="Srovnání metod a statistiky z metadat",
        description=(
            "Ze standardizovaných metadat operačních protokolů (OPE.Protokol — typ operace, "
            "nástroj transekce, rekonstrukce, řez, diagnóza) vidíte objektivní podíly komplikací "
            "Clavien–Dindo napříč všemi 500 případy. Vyzkoušejte přepnout dimenzi nebo filtr a pak klikněte na Dokončit."
        ),
        target_selector='[data-wt-target="cohorts-view"]',
        placement="bottom",
        tasks=(),
    )
    demo_timeline = replace(
        timeline, short_title="Časová osa a legenda", title="Jak číst časovou osu",
        description=(
            "Plná čára ukazuje stupeň Clavien–Dindo pro celý případ, v této ukázce IVb. "
            "Přerušovaná čára spojuje odhady podle zpráv dostupných v daný okamžik. "
            "Otevřete legendu a potom klikněte na označenou epikrízu D+16."
        ),
        tasks=(
            WalkthroughTask("open_legend", "Otevřít legendu"),
            WalkthroughTask("timeline_click", "Otevřít epikrízu D+16"),
        ),
        timeline_line="case",
    )
    case_steps = {
        "SYN-0448": (
            demo_timeline,
            replace(
                highlight_add,
                id="document",
                short_title="Epikríza D+16",
                title="Epikríza D+16",
                description="Prohlédněte si text otevřené epikrízy. Žlutě podtržené pasáže označil AI model.",
                tasks=(),
            ),
            WalkthroughStep(
                id="back_to_cases", stage=2, short_title="Zpět na seznam", title="Návrat na výběr pacienta",
                description="Zkrácenou verzi případu najdete v seznamu pacientů.",
                target_selector='[data-wt-target="top-bar"]',
                tasks=(WalkthroughTask("back_to_cases", "Vrátit se na seznam pacientů"),),
                click_selector='[data-wt-click="page-back"]',
                click_label="Klikněte na šipku zpět",
            ),
        ),
        "SYN-448-split": (
            replace(highlight_add, title="Přidat zvýraznění v epikríze D+6"),
            replace(highlight_remove, title="Odebrat zvýraznění v epikríze D+6"),
            replace(grade, short_title="Porovnat a změnit stupeň", title="Porovnat a upravit predikci",
                    target_selector='[data-wt-target="prediction-panel"]', description=(
                "Porovnejte graf otevřené zprávy s grafem celého zkráceného případu. "
                "Ukázkový výsledek je II, u plného případu IVb. "
                "Ruční volba posune plnou čáru v časové ose. Tlačítko Reset obnoví ukázkovou predikci."
            )),
            replace(save, title="Vyzkoušet uložení", description="Potvrzení v ukázce simuluje uložení klasifikace a anotací."),
        ),
    }
    demo_steps = []
    for case_id, scenario in DEMO_CASES.items():
        demo_steps.append(WalkthroughStep(
            id="load_case", stage=1, short_title=case_id, title=f"Otevřít {case_id}",
            description=f"{scenario.summary}.",
            target_selector='[data-wt-target="demo-row"]',
            tasks=(WalkthroughTask("load_case", f"Otevřít {case_id}"),),
            click_selector='[data-wt-target="demo-row"]',
            demo_case_id=case_id,
        ))
        demo_steps.extend(replace(step, demo_case_id=case_id) for step in case_steps[case_id])
    demo_steps.append(replace(cohorts_step, title="Srovnání metod a statistiky z metadat"))
    return demo_steps


def step_requirements_met(step: WalkthroughStep, completed_tasks: set[str]) -> bool:
    return all(task.key in completed_tasks for task in step.tasks if task.required)


def build_synthetic_demo_patient(item: CaseItem) -> TimelinePatient:
    """Replay bundled report annotations with illustrative grades, without calling inference."""
    scenario = DEMO_CASES[item.case_id]
    records = load_case_documents(item)
    text_indices = [index for index, record in enumerate(records) if not is_empty_report(record)]
    if not text_indices or item.path is None:
        raise ValueError(f"Demo case {item.case_id} has no reports")
    changes = {
        row["doc_index"]: row["change"]
        for row in pq.read_table(item.path, columns=["doc_index", "change"]).to_pylist()
    }

    def example_probabilities(score: int, confidence: float) -> dict[str, float]:
        neighbor = score - 1 if score > 0 else 1
        return {DINDO_MODEL_CLASSES[score]: confidence, DINDO_MODEL_CLASSES[neighbor]: 1.0 - confidence}

    documents = []
    for record in records:
        entry = TimelineDocument(record)
        documents.append(entry)
        if is_empty_report(record) or is_preoperative(record):
            continue

        _, day, _ = _parse_day_and_time(record.date_start)
        grade = next((grade for since, grade in reversed(scenario.grade_changes) if day >= since), "0")
        entry.score = DINDO_GRADES.index(grade)
        entry.class_probs = example_probabilities(entry.score, 0.72)
        change = changes.get(record.index)
        if change in IMPROVEMENT_LABELS:
            entry.predicted_improvement = change

        parts = ANNOTATION_RE.split(record.content_annotated)
        if "".join(parts) == record.content:
            offset = 0
            spans = []
            for index, part in enumerate(parts):
                end = offset + len(part)
                if index % 2 and part:
                    spans.append((offset, end, 1.0))
                offset = end
            entry.predicted_spans = tuple(spans)

    final_score = DINDO_GRADES.index(scenario.grade_changes[-1][1])
    return TimelinePatient(
        case_id=item.case_id,
        source_documents=records,
        documents=documents,
        case_class_probs=example_probabilities(final_score, 0.87),
        case_ai_score=final_score,
        initial_report_index=text_indices[-1],
        is_demo=True,
    )


def get_remote_model() -> "RemoteInferencer | None":
    """The inference server from `inference_server.toml`, or None if unconfigured or unreachable.

    Checked again for every case, so a server started after the UI is picked up without a restart.
    """
    if not INFERENCE_SERVER_CONFIG.is_file():
        return None
    from src.inference.remote import RemoteInferencer

    try:
        config = tomllib.loads(INFERENCE_SERVER_CONFIG.read_text(encoding="utf-8"))
        host, port = str(config["host"]).strip(), int(config["port"])
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError, ValueError):
        LOGGER.exception("Invalid inference server config %s", INFERENCE_SERVER_CONFIG)
        return None
    url = host if host.startswith(("http://", "https://")) else f"http://{host}:{port}"
    model = RemoteInferencer(url, timeout=float(config.get("request_timeout", 600.0)))
    if model.is_available(timeout=float(config.get("health_timeout", 2.0))):
        return model
    LOGGER.warning("Inference server %s unavailable; using progressive local inference", url)
    return None


@cache
def load_local_model() -> "Inferencer":
    from src.inference.inferencer import Inferencer

    return Inferencer.from_checkpoint(CHECKPOINT, device="auto")


def get_local_model() -> "Inferencer":
    with MODEL_LOAD_LOCK:
        return load_local_model()


def spans_in_report(result: "InferenceResult", offsets: tuple[int, int]) -> tuple[tuple[int, int, float], ...]:
    start, end = offsets
    return tuple(
        (max(span.start, start) - start, min(span.end, end) - start, span.score)
        for span in result.spans
        if start < end and span.start < end and start < span.end
    )


def predict_local_report(documents: list[DocumentRecord]) -> tuple["InferenceResult", tuple[tuple[int, int, float], ...]]:
    """Run a history prefix locally and retain the spans for its final report."""
    text, offsets = merge_document_text((document.date_start, document.content) for document in documents)
    with LOCAL_PREDICTION_LOCK:
        result = get_local_model().predict(text)
    return result, spans_in_report(result, offsets[-1])


def is_empty_report(document: DocumentRecord) -> bool:
    return not document.content.strip()


def is_preoperative(document: DocumentRecord) -> bool:
    """Reports dated before the operation day (D-1 and earlier) get no AI prediction."""
    return _parse_day_and_time(document.date_start)[1] < 0


def merge_highlight_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start < merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(end, previous_end))
        else:
            merged.append((start, end))
    return merged


def escape_document_text(text: str) -> str:
    # Preserve character offsets when the browser parses the escaped text as HTML.
    return escape(text).replace("\r", "&#13;").replace("\0", "\ufffd")


def highlight_document_text(text: str, spans: tuple[tuple[int, int, float | None], ...]) -> str:
    parts = []
    cursor = 0
    for start, end, probability in spans:
        if probability is None:
            source, title = "manual", "Ruční výběr"
        else:
            source, title = "predicted", f"Predikce AI · jistota {100 * probability:.0f} %"
        parts.append(escape_document_text(text[cursor:start]))
        parts.append(
            f'<mark class="document-highlight--{source}" data-span-start="{start}" data-span-end="{end}" '
            f'tabindex="0" role="button" aria-haspopup="dialog" title="{title}">{escape_document_text(text[start:end])}</mark>'
        )
        cursor = end
    parts.append(escape_document_text(text[cursor:]))
    return "".join(parts)


def last_report_timestamp(path: Path) -> str:
    """Read only the report timestamps needed by the patient picker."""
    try:
        with pq.ParquetFile(path) as parquet:
            timestamps = parquet.read(columns=["date_start"])["date_start"].to_pylist()
    except (OSError, ArrowException, KeyError):
        LOGGER.warning("Failed to read report timestamps for %s", path.name, exc_info=True)
        return "—"

    latest_date = "—"
    latest_key: tuple[int, ...] = ()
    for value in timestamps:
        if value is None:
            continue
        date_text = str(value).strip()
        if REL_TIME_RE.fullmatch(date_text):
            key = (0, *parse_relative_time(date_text))
            display = date_text.replace("T", " ")
        else:
            try:
                parsed = datetime.fromisoformat(date_text)
            except ValueError:
                continue
            ordered = parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed
            key = (1, ordered.toordinal(), ordered.hour, ordered.minute, ordered.second, ordered.microsecond)
            display = parsed.strftime("%d.%m.%Y %H:%M" if len(date_text) > 10 else "%d.%m.%Y")
        if key > latest_key:
            latest_key = key
            latest_date = display
    return latest_date


def discover_cases() -> list[CaseItem]:
    """List the featured case, curated examples, validation patients and up to ten training patients."""
    examples_dir = DATA_DIR / "parquet_good_examples"
    example_paths = sorted(path for path in examples_dir.glob("*.parquet") if path.is_file())
    example_ids = {path.stem for path in example_paths}
    validation_dir = DATA_DIR / "parquet_validation"
    validation_paths = sorted(
        path for path in validation_dir.glob("*.parquet")
        if path.is_file() and path.stem not in example_ids
    )
    listed_ids = example_ids | {path.stem for path in validation_paths}
    training_paths = sorted(
        path for path in (DATA_DIR / "parquet").glob("*.parquet")
        if path.is_file() and path.stem not in listed_ids
    )[:10]
    paths = [*example_paths, *validation_paths, *training_paths]
    positions = {path.stem: index for index, path in enumerate(paths)}
    positions["SYN-0489"] = -1
    paths.sort(key=lambda path: (
        positions.get(path.stem.removesuffix("-split"), positions[path.stem]),
        path.stem.endswith("-split"),
    ))
    return [
        CaseItem(
            case_id=path.stem,
            kind="parquet",
            source_label=path.parent.name,
            path=path,
            last_report_at=last_report_timestamp(path),
        )
        for path in paths
    ]


def load_case_documents(item: CaseItem) -> list[DocumentRecord]:
    if item.kind == "parquet" and item.path is not None:
        bundle = parse_patient_parquet(item.path.read_bytes(), item.path.name)
        return sorted(bundle.documents, key=lambda doc: doc.sort_key)
    if item.kind == "xml_dir" and item.path is not None:
        records: list[DocumentRecord] = []
        for idx, xml_path in enumerate(sorted(f for f in item.path.glob("*.xml") if f.is_file()), start=1):
            doc, = parse_patient_xml(xml_path.read_bytes(), xml_path.name).documents
            doc.index = idx
            records.append(doc)
        return sorted(records, key=lambda doc: doc.sort_key)
    return []


def patient_review_path(case_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in case_id)
    return SAVED_REVIEWS_DIR / f"{safe_id}.json"


def last_save_timestamp(case_id: str) -> str:
    try:
        payload = json.loads(patient_review_path(case_id).read_text(encoding="utf-8"))
        saved_at = datetime.fromisoformat(payload["saved_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return "—"
    return saved_at.strftime("%d.%m.%Y %H:%M:%S")


def load_patient_review(patient: TimelinePatient) -> ReviewEdits | None:
    try:
        payload = json.loads(patient_review_path(patient.case_id).read_text(encoding="utf-8"))
        if payload["patient_id"] != patient.case_id or payload["source_kind"] != patient.source_kind:
            return None
        saved_reports = {(row["index"], row["doc_type"], row["date_start"]): row for row in payload["documents"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None

    def score(grade: object) -> int | None:
        return DINDO_GRADES.index(grade) if grade in DINDO_GRADES else None

    def spans(value: object, length: int) -> HighlightRanges:
        if not isinstance(value, list):
            return ()
        return tuple(
            (span[0], span[1]) for span in value
            if isinstance(span, list) and len(span) == 2 and all(type(offset) is int for offset in span)
            and 0 <= span[0] < span[1] <= length
        )

    highlights = []
    report_scores = []
    for entry in patient.documents:
        report = entry.record
        row = saved_reports.get((report.index, report.doc_type, report.date_start), {})
        length = len(report.content)
        highlights.append((spans(row.get("manual_spans"), length), spans(row.get("removed_spans"), length)))
        report_scores.append(score(row.get("predicted_grade")))
    return ReviewEdits(
        score(payload.get("manual_case_grade")), tuple(highlights),
        score(payload.get("predicted_case_grade")), tuple(report_scores),
    )


def save_patient_review(patient: TimelinePatient) -> Path:
    """Persist clinician overrides and manual highlights to outputs/saved_reviews/<case_id>.json."""
    SAVED_REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = patient_review_path(patient.case_id)
    review = patient.review_edits()
    payload = {
        "hospital": "FN Brno - Fakultní nemocnice Brno",
        "patient_id": patient.case_id,
        "source_kind": patient.source_kind,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "predicted_case_grade": DINDO_GRADES[review.case_ai_score] if review.case_ai_score is not None else None,
        "manual_case_grade": (
            DINDO_GRADES[patient.manual_case_score] if patient.manual_case_score is not None else None
        ),
        "documents": [
            {
                "index": entry.record.index,
                "doc_type": entry.record.doc_type,
                "date_start": entry.record.date_start,
                "predicted_grade": DINDO_GRADES[score] if score is not None else None,
                "manual_spans": entry.manual_spans,
                "removed_spans": entry.removed_spans,
            }
            for entry, score in zip(patient.documents, review.report_scores, strict=True)
        ],
    }
    with TemporaryDirectory(dir=out_path.parent) as staging_dir:
        staged_review = Path(staging_dir) / out_path.name
        staged_review.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        staged_review.replace(out_path)
    return out_path


def render_section_heading(title: str, icon: str, *, large: bool = False) -> None:
    icon_box = "size-8" if large else "size-6"
    text_size = "text-base" if large else "text-xs"
    with ui.row(wrap=False).classes("w-full items-center gap-2 px-2 py-1"):
        ui.icon(icon, size="20px" if large else "16px").classes(
            f"{icon_box} shrink-0 justify-center rounded-md border border-[#68b5f0]/35 bg-[#243042] text-[#68b5f0]"
        ).props('aria-hidden="true"')
        ui.label(title).classes(
            f"{text_size} font-semibold uppercase tracking-wider text-[#ebf1f9]"
        ).props('role="heading" aria-level="2"')
        ui.element("span").classes("h-px flex-1 bg-[#4d617e]").props('aria-hidden="true"')


def render_probability_histogram(
    title: str, icon: str, header_color: str, probabilities: dict[str, float], unavailable: str,
) -> None:
    with ui.element("section").classes(
        "probability-histogram w-full min-w-0 flex flex-col gap-1.5 rounded-lg border border-[#4d617e] bg-[#243042]/50 p-2.5"
    ).props(
        f'aria-label="{title}"'
    ):
        with ui.row(wrap=False).classes("probability-heading items-center gap-1.5").style(f"color: {header_color}"):
            ui.icon(icon, size="16px").classes("shrink-0").props('aria-hidden="true"')
            ui.label(title).classes("text-xs font-semibold")
        with ui.element("div").classes("relative w-full"):
            with ui.column().classes("probability-rows w-full gap-1.5" + ("" if probabilities else " invisible")):
                for grade, label, color in zip(DINDO_GRADES, DINDO_MODEL_CLASSES, DINDO_COLORS, strict=True):
                    pct = 100 * probabilities.get(label, 0.0)
                    with ui.row(wrap=False).classes("probability-row w-full items-center gap-2 text-xs"):
                        ui.label(grade).classes("w-8 font-mono text-[#b3c3d9]")
                        with ui.element("div").classes("flex-1 h-2 rounded-full bg-[#243042] overflow-hidden"):
                            ui.element("div").classes("h-full rounded-full").style(f"width: {pct:.2f}%; background-color: {color}")
                        ui.label(f"{pct:.0f}%").classes("w-9 text-right font-mono tabular-nums text-[#b3c3d9]")
            if not probabilities:
                ui.label(unavailable).classes("absolute inset-0 text-xs text-[#b3c3d9]")


def render_prediction_card(
    entry: TimelineDocument,
    patient: TimelinePatient,
    on_manual_case_grade: Callable[[int | None], None],
) -> Callable[[], None]:
    """Per-report AI prediction (read-only) plus the whole-case grade, which is the only one editable by hand."""
    case_ai_score = patient.case_ai_score
    manual_case_score = patient.manual_case_score

    def refresh_report_prediction() -> None:
        day = _parse_day_and_time(entry.record.date_start)[0]
        if entry.is_analyzing:
            unavailable = "Probíhá AI analýza zprávy…"
        elif is_empty_report(entry.record):
            unavailable = "Zpráva nemá textový obsah."
        elif is_preoperative(entry.record):
            unavailable = "Předoperační zpráva (D−X) se nepredikuje."
        else:
            unavailable = "Predikce pro zprávu není dostupná."
        report_histogram.clear()
        with report_histogram:
            render_probability_histogram(
                "Vybraná zpráva" if day == "unknown" else f"Vybraná zpráva · {day}",
                "description", "#68b5f0", entry.class_probs, unavailable,
            )

    with ui.element("aside").classes(
        "prediction-panel fnb-box rounded-xl border border-[#4d617e] bg-[#314056] p-5 flex flex-col no-wrap gap-4 min-w-0 min-h-0"
    ).props('data-wt-target="prediction-panel"'):
        with ui.column().classes("prediction-summary w-full shrink-0 gap-3").props('data-wt-target="prediction"'):
            render_section_heading("Predikce komplikace", "insights")
            if patient.is_demo:
                ui.label("Ukázkové výsledky").classes(
                    "self-start rounded-md border border-[#f4bc54]/60 bg-[#f4bc54]/15 px-2 py-1 text-xs font-semibold text-[#f4bc54]"
                )

            # Final case classification: manual grade if set, otherwise the AI prediction.
            final_score = manual_case_score if manual_case_score is not None else case_ai_score
            with ui.row(wrap=False).classes(
                "prediction-verdict w-full shrink-0 items-center justify-between gap-2 rounded-xl border-2 px-3.5 py-2.5"
            ).style(
                f"border-color: {DINDO_COLORS[final_score]}; background-color: {DINDO_COLORS[final_score]}1f"
                if final_score is not None else "border-color: #4d617e; background-color: #243042"
            ).props('role="status"'):
                with ui.row().classes("min-w-0 items-baseline gap-x-2 gap-y-0"):
                    ui.label("Clavien–Dindo: třída" if final_score is not None else "Clavien–Dindo:").classes(
                        "text-lg font-medium leading-tight text-[#ebf1f9]"
                    )
                    if final_score is not None:
                        ui.label(DINDO_GRADES[final_score]).classes(
                            "text-2xl font-black leading-tight"
                        ).style(f"color: {DINDO_COLORS[final_score]}")
                    else:
                        ui.label("není dostupná").classes("text-2xl font-black leading-tight text-[#b3c3d9]")
                if final_score is not None:
                    with ui.row(wrap=False).classes("shrink-0 self-stretch items-center border-l border-[#4d617e] pl-2"):
                        ui.label("Ručně" if manual_case_score is not None else "AI").classes(
                            "text-sm px-2 py-0.5 rounded bg-[#243042] border border-[#4d617e] text-[#ebf1f9] font-bold"
                        )

            with ui.element("div").classes("probability-histograms w-full grid gap-3"):
                report_histogram = ui.element("div").classes("w-full")
                refresh_report_prediction()
                render_probability_histogram(
                    "Celý případ · finální predikce", "folder_open", "#6ee7b7", patient.case_class_probs,
                    "Predikce pro celý případ není dostupná.",
                )

        # Manual grade editor — whole case only
        with ui.element("div").classes(
            "grade-editor fnb-box w-full mt-auto shrink-0 p-3.5 rounded-xl border-2 border-[#68b5f0]/55 bg-[#243042]/75 flex flex-col gap-2.5"
        ).props('data-wt-target="grade-editor"'):
            with ui.column().classes("grade-editor-header w-full gap-1.5 rounded-md border border-[#4d617e] bg-[#314056]/80 p-2"):
                with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                    with ui.row(wrap=False).classes("min-w-0 items-center gap-1.5 text-xs font-semibold text-[#ebf1f9]"):
                        ui.icon("border_color", size="16px").classes("shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
                        ui.label("Ruční stupeň")
                    reset_btn = ui.button(
                        "Reset", icon="restart_alt", color=None, on_click=lambda: on_manual_case_grade(None)
                    ).props("flat dense no-caps").classes(
                        "fnb-box h-8 shrink-0 rounded-md border border-[#4d617e] bg-[#243042] px-2 text-xs text-[#ebf1f9]"
                    )
                    if manual_case_score is None:
                        reset_btn.disable()
                    with reset_btn:
                        ui.tooltip("Zruší ruční celkový stupeň a vrátí predikci AI").props("delay=350")
                with ui.row(wrap=False).classes("w-full items-center gap-1.5 text-xs text-[#b3c3d9]"):
                    ui.icon("info_outline", size="14px").classes("shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
                    ui.label("Klikněte na požadovaný stupeň.")

            with ui.grid(columns=4).classes("grade-buttons w-full gap-1.5").props('data-wt-click="grade-buttons"'):
                for idx, (grade, color) in enumerate(zip(DINDO_GRADES, DINDO_COLORS, strict=True)):
                    selected = manual_case_score == idx
                    bg = f"{color}38" if selected else f"{color}16"
                    border = color if selected else f"{color}66"
                    text_color = "#f8fafc" if selected else color
                    glow = f"box-shadow: 0 0 14px {color}55;" if selected else ""
                    btn = ui.button(
                        grade, color=None, on_click=lambda s=idx: on_manual_case_grade(s)
                    ).props("flat dense no-caps").classes(
                        "grade-btn py-1.5 rounded-md border text-center text-xs font-semibold"
                    ).style(
                        f"--grade-color:{color}; border-color:{border}; background-color:{bg}; color:{text_color}; {glow}"
                    )
                    with btn:
                        ui.tooltip(f"Celkový stupeň případu {grade} · přepíše predikci AI").props("delay=350")
    return refresh_report_prediction


def render_document_card(
    entry: TimelineDocument, on_highlights_changed: Callable[[HighlightOperation | None], None],
) -> Callable[[], None]:
    document = entry.record
    _, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
    content: ui.html | None = None
    history_buttons: list[ui.button] = []

    def refresh_prediction() -> None:
        prediction = entry.predicted_improvement
        improvement.set_text(f"Vývoj stavu podle modelu · {IMPROVEMENT_LABELS[prediction]}" if prediction else "")
        improvement.set_visibility(prediction is not None)
        if content is not None:
            content.set_content(highlight_document_text(document.content, entry.spans))
        for button, history in zip(history_buttons, (entry.highlight_undo, entry.highlight_redo)):
            button.set_enabled(bool(history))

    def restore_highlight(redo: bool) -> None:
        if entry.restore_highlight_edit(redo=redo):
            refresh_prediction()
            on_highlights_changed(None)

    def edit_highlight(event: events.GenericEventArguments) -> None:
        if not isinstance(event.args, dict):
            return
        start, end = event.args.get("start"), event.args.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(document.content):
            return
        operation = event.args.get("operation")
        if operation == "remove":
            changed = entry.remove_highlight(start, end)
        elif operation == "add" and document.content[start:end].strip():
            changed = entry.add_highlight(start, end)
        else:
            return
        if changed:
            refresh_prediction()
            on_highlights_changed(operation)

    with ui.element("article").classes(
        "document-panel fnb-box rounded-xl border border-[#4d617e] bg-[#314056] p-5 flex flex-col no-wrap gap-3 min-w-0 min-h-0"
    ).props('data-wt-target="document"'):
        with ui.row().classes(
            "document-panel-header w-full shrink-0 items-start justify-between gap-3 border-b border-[#4d617e] pb-3"
        ):
            with ui.column().classes("gap-1 min-w-0"):
                with ui.row().classes("min-w-0 items-center gap-x-2 gap-y-1"):
                    if document.doc_type != title:
                        ui.label(document.doc_type).classes(
                            "inline-flex min-h-8 max-w-full items-center break-all rounded-md border border-[#68b5f0]/40 "
                            "bg-[#0b2265] px-2.5 py-1 text-xs font-semibold text-[#68b5f0]"
                        )
                    ui.label(title).classes(
                        "text-2xl font-semibold leading-tight text-[#ebf1f9]"
                    ).props('role="heading" aria-level="2"')
                meta_parts = [f"Začátek · {document.date_start or 'Datum neuvedeno'}"]
                if document.date_end:
                    meta_parts.append(f"Konec · {document.date_end}")
                ui.label(" · ".join(meta_parts)).classes("text-xs text-[#b3c3d9]")
                improvement = ui.label().classes("text-xs font-semibold text-[#ebf1f9]")

            if document.content.strip():
                with ui.column().classes(
                    "document-toolbar ml-auto w-96 max-w-full gap-2 rounded-md border border-[#4d617e] bg-[#243042]/75 p-3"
                ):
                    with ui.row(wrap=False).classes("document-toolbar-heading w-full items-center justify-between gap-2"):
                        with ui.row(wrap=False).classes(
                            "min-w-0 flex-1 items-center gap-2 text-sm font-semibold text-[#ebf1f9]"
                        ):
                            ui.icon("border_color", size="18px").classes("shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
                            ui.label("Zvýraznění textu")
                        with ui.row(wrap=False).classes(
                            "shrink-0 items-stretch gap-0 overflow-hidden rounded-md border border-[#4d617e] "
                            "divide-x divide-[#4d617e] bg-[#243042]"
                        ).props('role="group" aria-label="Historie zvýraznění"'):
                            for icon_name, label, redo in (("undo", "Vrátit zvýraznění", False), ("redo", "Zopakovat zvýraznění", True)):
                                history_buttons.append(ui.button(
                                    icon=icon_name, color=None, on_click=lambda redo=redo: restore_highlight(redo),
                                ).props(f'flat dense square padding="0" aria-label="{label}" title="{label}"').classes(
                                    "size-9 shrink-0 text-[#ebf1f9] hover:bg-[#3a4b64]"
                                ))
                    with ui.row(wrap=False).classes(
                        "w-full items-center gap-1.5 text-xs text-[#b3c3d9]"
                    ):
                        ui.icon("info_outline", size="14px").classes("shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
                        ui.label("Označte text a klikněte pravým tlačítkem.")

        with ui.element("div").classes(
            "document-body fnb-box w-full flex-1 min-h-0 flex flex-col rounded-lg border border-[#4d617e] bg-[#243042]/50"
        ):
            with ui.column().classes("document-scroll w-full flex-1 min-h-0 no-wrap gap-4 px-3 py-2").props(
                'tabindex="0" role="region" aria-label="Obsah zprávy"'
            ):
                if document.content.strip():
                    content = ui.html(sanitize=False).style(
                        DOCUMENT_TEXT_STYLE
                    ).classes("document-content w-full text-base leading-relaxed text-[#ebf1f9]")
                    for event_type in ("contextmenu", "keydown"):
                        content.on(event_type, edit_highlight, js_handler="event => globalThis.documentHighlights.handle(event, emit)")
                else:
                    ui.label("Dokument nemá textový obsah.").classes("text-sm font-medium text-amber-300")

                if document.note:
                    ui.label(document.note).style(DOCUMENT_TEXT_STYLE).classes("text-sm text-[#b3c3d9]")
                if document.metadata:
                    with ui.expansion("Metadata").props("dense").classes(
                        "w-full rounded-lg border border-[#4d617e] bg-[#243042]/60 text-xs"
                    ):
                        for key, value in document.metadata.items():
                            ui.label(f"{key} · {value}").style(DOCUMENT_TEXT_STYLE).classes("text-xs text-[#b3c3d9]")
    refresh_prediction()
    return refresh_prediction


def render_patient(
    patient: TimelinePatient,
    timeline_panel: ui.element,
    on_timeline_click: Callable[[], None] | None = None,
    on_highlight_edit: Callable[[HighlightOperation], None] | None = None,
    on_grade_change: Callable[[], None] | None = None,
    on_legend_open: Callable[[], None] | None = None,
) -> Callable[[int | None], None] | None:
    if not patient.documents:
        ui.label("Tento případ neobsahuje žádné dokumenty.").classes("text-sm text-[#b3c3d9]")
        return

    selected_point: TimelinePoint | None = None
    selected_document = patient.documents[patient.initial_report_index]
    refresh_selected_document: Callable[[], None]
    refresh_selected_prediction: Callable[[], None]
    points: list[TimelinePoint] = []
    report_count = len(patient.documents)
    initial_index = patient.initial_report_index % report_count
    guide_index = initial_index
    if on_timeline_click is not None:
        scenario = DEMO_CASES.get(patient.case_id) if patient.is_demo else None
        guide_index = min(
            (index for index, entry in enumerate(patient.documents) if not is_empty_report(entry.record)),
            key=lambda index: (
                scenario is not None and patient.documents[index].record.index != scenario.document_index,
                patient.documents[index].record.doc_type != "INP.Epikriza",
                not patient.documents[index].spans,
                index == initial_index,
                abs(index - initial_index),
            ),
            default=initial_index,
        )

    def handle_highlights_changed(
        entry: TimelineDocument, point: TimelinePoint, operation: HighlightOperation | None,
    ) -> None:
        update_timeline_point(entry, point)
        if operation is not None and on_highlight_edit is not None:
            on_highlight_edit(operation)

    def show_document(entry: TimelineDocument, point: TimelinePoint) -> None:
        nonlocal refresh_selected_document, refresh_selected_prediction
        detail.clear()
        with detail:
            with ui.element("div").classes("workspace-detail w-full flex-1 min-h-0 grid gap-4 items-stretch"):
                refresh_selected_document = render_document_card(
                    entry, lambda operation: handle_highlights_changed(entry, point, operation)
                )
                refresh_selected_prediction = render_prediction_card(entry, patient, apply_manual_case_score)

    def open_document(entry: TimelineDocument, point: TimelinePoint, *, user_initiated: bool = False) -> None:
        nonlocal selected_point, selected_document
        if selected_point is not None:
            selected_point.button.props["aria-pressed"] = "false"
        selected_point = point
        selected_document = entry
        point.button.props["aria-pressed"] = "true"
        show_document(entry, point)
        if user_initiated:
            ui.run_javascript(
                "globalThis.timelinePan.revealPoint("
                f'document.getElementById("{scroller.html_id}"), '
                f'document.getElementById("{point.button.html_id}"))'
            )
        if user_initiated and patient.is_demo:
            patient.initial_report_index = points.index(point)
        if user_initiated and point is points[guide_index] and on_timeline_click is not None:
            on_timeline_click()

    def update_timeline_point(entry: TimelineDocument, point: TimelinePoint) -> None:
        document = entry.record
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE
        caption = document.date_start.partition(" ")[0].partition("T")[0] or "—"
        description = f"{document.doc_type} · {document.date_start or 'Datum neuvedeno'}"

        is_empty = is_empty_report(document)
        span_count = 0 if is_empty else len(entry.spans)
        point.span_badge.set_visibility(bool(span_count))
        point.span_count.set_text(f"{span_count} důležité")
        if span_count:
            description += f" · Důležité pasáže: {span_count}"

        if is_empty:
            caption += " · Bez textu"
            description += " · Bez textového obsahu"
            icon_colors = "border border-[#4d617e] bg-[#243042] text-[#6b7a90]"
        elif is_operation:
            icon_colors = "border-2 border-cyan-300 bg-cyan-500/30 text-cyan-100 ring-2 ring-cyan-300/40"
        elif span_count:
            icon_colors = "border-2 border-[#c9a55a] bg-[#c9a55a]/15 text-[#e3c98f] ring-1 ring-[#c9a55a]/30"
        else:
            icon_colors = "border border-[#4d617e] bg-[#314056] text-[#68b5f0]"

        icon_size = "size-11" if is_operation and not is_empty else "size-8"
        point.icon.classes(replace=f"timeline-marker-icon {icon_size} justify-center rounded-full {icon_colors}")
        point.caption.set_text(caption)
        improvement = entry.predicted_improvement
        marker_color = IMPROVEMENT_MARKERS.get(improvement) if improvement and not is_empty else None
        point.icon.style(
            f"outline: 2px solid {marker_color or 'transparent'}; outline-offset: 2px; "
            f"--timeline-aura: {marker_color or 'var(--fnb-accent)'}"
        )
        point.improvement.set_visibility(bool(marker_color))
        if marker_color:
            point.improvement.set_text(IMPROVEMENT_LABELS[improvement].lower())
            point.improvement.style(f"color: {marker_color}")
        if improvement is not None and not is_empty:
            description += f" · Vývoj stavu podle modelu: {IMPROVEMENT_LABELS[improvement]}"
        point.spinner.set_visibility(entry.is_analyzing)
        if entry.is_analyzing:
            description += " · Probíhá AI analýza zprávy"
        point.button.props["aria-label"] = description

    def add_timeline_point(entry: TimelineDocument) -> ui.button:
        document = entry.record
        icon, title = DOCUMENT_TYPES.get(document.doc_type, ("description", document.doc_type))
        is_empty = is_empty_report(document)
        is_operation = document.doc_type == OPERATION_DOCUMENT_TYPE and not is_empty
        with ui.button(color=None).props('flat no-caps padding="0"').classes(
            "timeline-point rounded-lg border border-transparent "
            + ("text-[#8796ab] opacity-60 hover:opacity-90" if is_empty else "text-[#ebf1f9]")
        ).style(
            f"position: absolute; width: {TIMELINE_POINT_WIDTH_REM}rem; transform: translateX(-50%)"
        ) as point:
            if is_operation:
                title_classes = "text-sm font-bold text-cyan-200"
            elif is_empty:
                title_classes = "text-xs font-medium text-[#8796ab]"
            else:
                title_classes = "text-xs font-semibold text-[#ebf1f9]"
            with ui.column().classes("w-full items-center gap-0.5 py-1"):
                with ui.column().classes("timeline-point-main items-center gap-0.5 rounded-lg pb-0.5"):
                    with ui.row().classes("timeline-icon-row relative items-center justify-center"):
                        symbol = ui.icon(icon, size="24px" if is_operation else "18px")
                        spinner = ui.spinner("oval", size="3rem", color="cyan-3").classes(
                            "pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2"
                        ).props('aria-hidden="true"')
                    ui.label(title).classes(f"w-full truncate px-1 text-center {title_classes}")
                    caption = ui.label().classes("whitespace-nowrap text-[11px] leading-4 text-[#b3c3d9]")
                improvement = ui.label().classes(
                    "pointer-events-none mt-0.5 whitespace-nowrap text-[11px] font-semibold leading-none"
                ).props('aria-hidden="true"')
                with ui.row(wrap=False).classes(
                    "pointer-events-none mt-0.5 items-center rounded-sm border border-[#c9a55a]/50 "
                    "bg-[#c9a55a]/20 px-1.5 py-px text-[11px] font-semibold leading-4 text-[#e3c98f]"
                ).props('aria-hidden="true"') as span_badge:
                    span_count = ui.label()
        point.props["aria-pressed"] = "false"
        point.props["data-empty"] = str(is_empty).lower()
        timeline_point = TimelinePoint(point, symbol, caption, span_badge, span_count, improvement, spinner)
        point.on_click(lambda: open_document(entry, timeline_point, user_initiated=True))
        update_timeline_point(entry, timeline_point)
        points.append(timeline_point)
        return point

    def update_chart() -> None:
        chart_data = []
        for index, entry in enumerate(patient.documents):
            record = entry.record
            score = entry.score
            source = f"AI {entry.class_probs[DINDO_MODEL_CLASSES[score]]:.1%}" if score is not None else "bez predikce"

            sample: dict[str, object] = {
                "name": f"{record.date_start or 'Datum neuvedeno'} · {record.doc_type} · {source}",
                "value": [index + 0.5, score],
            }
            is_operation = record.doc_type == OPERATION_DOCUMENT_TYPE
            if is_operation:
                sample["symbolSize"] = 18
                sample["itemStyle"] = {"color": DAY0_COLOR, "borderColor": "#cffafe", "borderWidth": 2}
            chart_data.append(sample)

        chart.options["series"][0]["data"] = chart_data
        case_series = chart.options["series"][1]
        case_series["data"], case_series["lineStyle"]["color"] = case_prediction_line(report_count)
        chart.update()

    def refresh_report(index: int | None) -> None:
        if index is None:
            for entry, point in zip(patient.documents, points, strict=True):
                update_timeline_point(entry, point)
            update_chart()
            if selected_point is not None:
                show_document(selected_document, selected_point)
            return
        entry = patient.documents[index]
        update_timeline_point(entry, points[index])
        if not entry.is_analyzing:
            update_chart()
        if entry is selected_document:
            refresh_selected_prediction()
            if not entry.is_analyzing:
                refresh_selected_document()

    def apply_manual_case_score(score: int | None) -> None:
        patient.manual_case_score = score
        update_chart()
        if selected_point is not None:
            show_document(selected_document, selected_point)
        if on_grade_change is not None:
            on_grade_change()

    def case_prediction_line(added: int) -> tuple[list[dict[str, object]], str]:
        """Whole-case (global) prediction as a solid line spanning the whole timeline, with its grade color."""
        if patient.manual_case_score is not None:
            score = patient.manual_case_score
            label = f"Celý případ · {DINDO_GRADES[score]} · ručně"
        elif patient.case_ai_score is not None:
            score = patient.case_ai_score
            pct = 100 * patient.case_class_probs[DINDO_MODEL_CLASSES[score]]
            label = f"Celý případ · {DINDO_GRADES[score]} · AI {pct:.0f} %"
        else:
            return [], "#6ee7b7"
        color = DINDO_COLORS[score]
        return [
            {"value": [0, score]},
            {
                "value": [added, score],
                "label": {
                    "show": True, "position": "top", "align": "right", "offset": [-8, 0],
                    "formatter": label,
                    "color": color, "fontSize": 13, "fontWeight": "bold",
                },
            },
        ], color

    detail = ui.column().classes("w-full flex-1 min-h-0 gap-0")

    def toggle_legend() -> None:
        expanded = not timeline_legend.visible
        timeline_legend.set_visibility(expanded)
        legend_button.props["aria-expanded"] = str(expanded).lower()
        legend_button.props["title"] = "Kliknutím zavřete legendu" if expanded else "Kliknutím otevřete legendu"
        legend_button.props["icon-right"] = "expand_less" if expanded else "expand_more"
        if expanded and on_legend_open is not None:
            on_legend_open()

    with timeline_panel:
        with ui.element("div").classes(
            "fnb-box relative w-full rounded-xl border border-[#4d617e] bg-[#314056] px-4 py-2.5 flex flex-col gap-2"
        ).props('data-wt-target="timeline"'):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                ui.label("Časová osa & Skóre Clavien–Dindo").classes("text-xs font-semibold text-[#ebf1f9]")
                with ui.row().classes("items-center gap-1.5 sm:ml-auto"):
                    with ui.row(wrap=False).classes(
                        "min-h-8 items-center gap-1.5 rounded-md bg-[#243042] px-2.5 text-xs text-[#b3c3d9]"
                    ):
                        ui.icon("info_outline", size="16px").props('aria-hidden="true"')
                        ui.label("Klikněte na zprávu pod grafem")
                    legend_button = ui.button("Legenda", color=None, on_click=toggle_legend).props(
                        'unelevated dense no-caps icon-right=expand_more aria-expanded="false" '
                        'title="Kliknutím otevřete legendu" data-wt-click="timeline-legend"'
                    ).classes(
                        "min-h-8 shrink-0 rounded-md bg-[#68b5f0] px-2.5 text-xs font-semibold text-[#0c1220] hover:bg-[#9ed2f6]"
                    )
            with ui.column().classes(
                "timeline-legend w-full gap-2 rounded-lg border border-[#4d617e] bg-[#243042] px-3 py-2 text-xs text-[#ebf1f9]"
            ).props('role="region" aria-label="Legenda časové osy"') as timeline_legend:
                with ui.row().classes("items-center gap-x-5 gap-y-2"):
                    for line_style, label in (("dashed", "AI stupeň zprávy"), ("solid", "Výsledný stupeň případu")):
                        with ui.row(wrap=False).classes("items-center gap-2"):
                            with ui.element("span").classes("relative w-7 shrink-0").style(
                                f"border-top: 2px {line_style} #86efac"
                            ).props('aria-hidden="true"'):
                                if line_style == "dashed":
                                    ui.element("span").classes("absolute -top-1 left-3 size-1.5 rounded-full bg-[#86efac]")
                            ui.label(label)
                    for color, label in (
                        (DAY0_COLOR, "Den operace"),
                        ("#e3c98f", "Důležité pasáže"),
                        (IMPROVEMENT_MARKERS["better"], "Zlepšení"),
                        (IMPROVEMENT_MARKERS["worse"], "Zhoršení"),
                    ):
                        with ui.row(wrap=False).classes("items-center gap-2"):
                            ui.element("span").classes("size-2 shrink-0 rounded-full").style(
                                f"background-color: {color}"
                            ).props('aria-hidden="true"')
                            ui.label(label)
                with ui.row().classes("items-center gap-2"):
                    ui.label("Stupně Clavien–Dindo").classes("text-[#b3c3d9]")
                    for grade, color in zip(DINDO_GRADES, DINDO_COLORS, strict=True):
                        ui.label(grade).classes("min-w-7 rounded border px-1.5 text-center font-semibold").style(
                            f"border-color: {color}; color: {color}; background-color: {color}16"
                        )
            timeline_legend.set_visibility(False)
            legend_button.props["aria-controls"] = timeline_legend.html_id

            with ui.row(wrap=False).classes(
                "w-full items-start gap-0 rounded-lg border border-[#4d617e] bg-[#243042] overflow-hidden"
            ) as plot_row:
                with ui.element("aside").classes(
                    f"timeline-yaxis relative w-10 shrink-0 select-none {CHART_HEIGHT_CLASSES}"
                ).props('aria-label="Stupnice Clavien–Dindo"').style(f"background-color: {CHART_BACKGROUND}"):
                    with ui.element("div").classes("absolute inset-x-0 border-r border-[#4d617e]").style(
                        f"top: {CHART_VERTICAL_PADDING}px; bottom: {CHART_VERTICAL_PADDING}px"
                    ):
                        for score in reversed(range(len(DINDO_GRADES))):
                            top = 100 * (1 - score / DINDO_MAX_SCORE)
                            ui.label(DINDO_GRADES[score]).classes(
                                "timeline-grade-label absolute w-full -translate-y-1/2 text-center text-[11px] font-semibold"
                            ).style(f"top: {top}%; color: {DINDO_COLORS[score]}")

            with plot_row, ui.element("div").classes(
                "timeline-scroll min-w-0 flex-1 select-none overflow-x-scroll overflow-y-hidden"
            ) as scroller:
                scroller.on("scroll.passive", js_handler="(event) => globalThis.timelinePan.refreshVisibility(event.currentTarget)")
                for event_name in (
                    "pointerdown", "pointermove", "pointerup", "pointercancel",
                    "lostpointercapture", "wheel", "click",
                ):
                    scroller.on(f"{event_name}.capture", js_handler=f"(event) => globalThis.timelinePan.{event_name}(event)")

                with ui.column().classes("timeline-track relative w-full gap-0").style(
                    f"min-width: {report_count * TIMELINE_POINT_WIDTH_REM}rem"
                ):
                    with ui.element("div").classes("relative w-full"):
                        chart = ui.echart({
                            "animation": False,
                            "backgroundColor": CHART_BACKGROUND,
                            "grid": {
                                "left": 0, "right": 0,
                                "top": CHART_VERTICAL_PADDING, "bottom": CHART_VERTICAL_PADDING,
                            },
                            "tooltip": {
                                "trigger": "item",
                                "confine": True,
                                "backgroundColor": "#131c2e",
                                "borderColor": "#68b5f0",
                                "textStyle": {"color": "#ebf1f9", "fontSize": 14},
                                "extraCssText": "font-size: 0.875rem; line-height: 1.5;",
                                ":valueFormatter": DINDO_GRADE_FORMATTER,
                            },
                            "xAxis": {"type": "value", "min": 0, "max": report_count, "show": False},
                            "yAxis": {
                                "type": "value", "min": 0, "max": DINDO_MAX_SCORE, "interval": 1,
                                "axisLabel": {"show": False},
                                "splitLine": {"lineStyle": {"color": "#3a4b64", "width": 1}},
                            },
                            "visualMap": {
                                "seriesIndex": 0,
                                "type": "continuous", "show": False, "dimension": 1, "min": 0, "max": DINDO_MAX_SCORE,
                                "inRange": {"color": DINDO_COLORS},
                            },
                            "series": [{
                                "type": "line", "name": "Skóre", "data": [],
                                "encode": {"x": 0, "y": 1, "tooltip": [1]},
                                "connectNulls": True,
                                "symbol": "circle", "symbolSize": 11, "clip": False,
                                "lineStyle": {"width": 2.5, "type": "dashed"},
                                "itemStyle": {"borderColor": "#243042", "borderWidth": 1.5},
                                "z": 3,
                            }, {
                                "type": "line", "name": "Celý případ", "data": [],
                                "encode": {"x": 0, "y": 1},
                                "symbol": "none", "clip": False, "silent": True, "z": 2,
                                "lineStyle": {"width": 3, "type": "solid"},
                                "tooltip": {"show": False},
                            }],
                        }, renderer="svg").classes(f"timeline-chart w-full {CHART_HEIGHT_CLASSES}")
                    with ui.element("nav").classes("w-full").props('aria-label="Časová osa dokumentů"'):
                        with ui.element("div").classes("timeline-lane relative w-full"):
                            inset = 50 / report_count
                            ui.element("div").classes(
                                "timeline-lane-line pointer-events-none absolute h-0.5 bg-[#4d617e]"
                            ).style(f"left: {inset}%; right: {inset}%")
                            for index, entry in enumerate(patient.documents):
                                plot_position = (index + 0.5) / report_count
                                point = add_timeline_point(entry)
                                point.style(f"left: {100 * plot_position}%")
                                point.props["data-timeline-x"] = plot_position
                                if on_timeline_click is not None and index == guide_index:
                                    point.props["data-wt-click"] = "timeline-report"

    update_chart()
    initial_point = points[initial_index]
    open_document(selected_document, initial_point)
    scroll_target_index = guide_index if on_timeline_click is not None else (len(points) - 1)
    ui.run_javascript(
        "requestAnimationFrame(() => {"
        f'const scroller = document.getElementById("{scroller.html_id}");'
        "if (!scroller) return;"
        f'const point = document.getElementById("{points[scroll_target_index].button.html_id}");'
        "globalThis.timelinePan.observeViewport(scroller, point);"
        "})"
    )
    return refresh_report


def render_cohort_comparison(
    container: ui.element,
    cases: list[CohortCase],
    get_lang: Callable[[], str] = lambda: "cs",
) -> Callable[[], None]:
    """Render objective CDC grade comparison across regex/metadata-extracted surgical cohorts."""
    container.clear()
    if not cases:
        with container:
            ui.label("Nebyla nalezena žádná XML data v data/original + data/labels.csv.").classes("text-sm text-[#b3c3d9]")
        return lambda: None

    dim_options = {spec.key: spec.label for spec in COHORT_DIMENSIONS}
    metric_options = {key: label for key, (label, _) in METRIC_SPECS.items()}

    def filter_options(dim_key: str) -> dict[str, str]:
        values = sorted({c.value_for(dim_key) for c in cases})
        return {"": "Všechny", **{v: v for v in values}}

    state = {
        "dimension": "transection_tool",
        "metric": "iiib",
        "filter_procedure": "",
        "filter_dg": "",
        "filter_texture": "",
        "group_a": "",
        "group_b": "",
    }

    with container:
        with ui.element("div").classes(
            "fnb-box w-full flex-1 flex flex-col no-wrap min-h-0 rounded-xl border border-[#4d617e] bg-[#314056] p-5 gap-4 overflow-y-auto"
        ):
            # Header
            with ui.row().classes("w-full items-center justify-between gap-3 border-b border-[#4d617e] pb-3.5"):
                with ui.row(wrap=False).classes("min-w-0 items-center gap-3"):
                    ui.icon("analytics", size="20px").classes(
                        "size-9 shrink-0 justify-center rounded-lg border border-[#68b5f0]/35 "
                        "bg-[#243042] text-[#68b5f0]"
                    ).props('aria-hidden="true"')
                    with ui.column().classes("min-w-0 gap-0.5"):
                        ui.label("Srovnání metod a postupů (CDC)").classes(
                            "text-lg font-semibold text-[#ebf1f9]"
                        ).props('role="heading" aria-level="2"')
                        source_caption = ui.label("").classes("text-xs text-[#b3c3d9]")
                cohort_count_badge = ui.label("").classes(
                    "shrink-0 rounded-full border border-[#68b5f0]/40 bg-[#243042] px-3 py-1 text-xs font-semibold text-[#ebf1f9] tabular-nums"
                )

            # Dataset KPI summary strip (live for current filter)
            kpi_host = ui.element("div").classes("w-full grid grid-cols-2 sm:grid-cols-5 gap-2.5")

            # Controls: dimension, metric, subgroup filters (5-across on wide monitors, clean grid on laptops/tablets)
            with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-5 gap-3 items-end"):
                dim_select = ui.select(
                    options=dim_options,
                    value=state["dimension"],
                    label="Srovnat podle",
                ).props("dense outlined dark").classes("w-full min-w-0")
                with dim_select:
                    ui.tooltip(
                        "Vybere parametr z metadat operačního protokolu (OPE.Protokol), podle kterého se případy rozdělí."
                    ).props("delay=300")
                metric_select = ui.select(
                    options=metric_options,
                    value=state["metric"],
                    label="Sledovaná metrika",
                ).props("dense outlined dark").classes("w-full min-w-0")
                with metric_select:
                    ui.tooltip(
                        "Určí práh závažnosti Clavien–Dindo porovnávaný mezi Metodou A a Metodou B."
                    ).props("delay=300")
                proc_filter = ui.select(
                    options=filter_options("procedure"),
                    value="",
                    label="Filtr: Typ operace",
                ).props("dense outlined dark").classes("w-full min-w-0")
                dg_filter = ui.select(
                    options=filter_options("dg"),
                    value="",
                    label="Filtr: Diagnóza",
                ).props("dense outlined dark").classes("w-full min-w-0")
                tex_filter = ui.select(
                    options=filter_options("pancreas_texture"),
                    value="",
                    label="Filtr: Pankreas",
                ).props("dense outlined dark").classes("w-full min-w-0")

            # Head-to-head A vs B comparison card
            with ui.element("div").classes(
                "fnb-box w-full rounded-xl border border-[#68b5f0]/45 bg-[#243042] p-4 flex flex-col gap-3"
            ):
                with ui.row().classes("w-full items-center gap-3"):
                    select_a = ui.select(options=[], label="Metoda A").props("dense outlined dark").classes("min-w-[11rem] flex-1")
                    ui.label("vs.").classes("text-xs font-semibold text-[#b3c3d9] shrink-0")
                    select_b = ui.select(options=[], label="Metoda B").props("dense outlined dark").classes("min-w-[11rem] flex-1")
                    delta_badge = ui.label("").classes(
                        "shrink-0 rounded-full px-3 py-1 text-xs font-bold tabular-nums cursor-help"
                    )
                    with delta_badge:
                        ui.tooltip(
                            "Rozdíl v procentních bodech (Metoda A − Metoda B). Záporná hodnota znamená méně komplikací u Metody A."
                        ).props("delay=300")
                comparison_text = ui.label("").classes("text-sm font-medium text-[#ebf1f9]")

            # Bottom workspace: full-width chart on top + full-width table below (never overlaps or clips on any monitor)
            with ui.column().classes("w-full min-w-0 gap-4"):
                # Stacked 100% CDC bar chart
                with ui.element("div").classes(
                    "fnb-box w-full min-w-0 overflow-hidden rounded-xl border border-[#4d617e] bg-[#243042] p-4 flex flex-col gap-2"
                ):
                    ui.label("Rozložení stupňů Clavien–Dindo podle skupiny (%)").classes("text-xs font-semibold text-[#b3c3d9]")
                    chart = ui.echart({}, renderer="svg").classes("cohort-chart w-full h-64 sm:h-72 lg:h-80")

                # Summary table
                with ui.element("div").classes(
                    "fnb-box w-full min-w-0 rounded-xl border border-[#4d617e] bg-[#243042] p-4 flex flex-col gap-2 overflow-x-auto"
                ):
                    ui.label("Přehled podle skupin").classes("text-xs font-semibold text-[#b3c3d9]")
                    table_host = ui.column().classes("w-full min-w-[28rem] gap-1.5")

    updating_ab = False

    def refresh_comparison_banner(groups: list) -> None:
        by_val = {g.value: g for g in groups}
        ga = by_val.get(state["group_a"])
        gb = by_val.get(state["group_b"])
        if ga is None or gb is None:
            comparison_text.set_text("Pro přímé srovnání jsou potřeba alespoň dvě skupiny v aktuálním filtru.")
            delta_badge.set_text("—")
            delta_badge.style("background-color: #3a4b64; color: #b3c3d9;")
            return
        text, diff = format_comparison(ga, gb, state["metric"], lang=get_lang())
        comparison_text.set_text(text)
        sign = "+" if diff > 0 else ""
        unit = "pp" if get_lang() == "en" else "p. b."
        delta_badge.set_text(f"{sign}{diff:.1f} {unit}")
        if abs(diff) < 0.05:
            delta_badge.style("background-color: #3a4b64; color: #ebf1f9;")
        elif diff < 0:
            delta_badge.style("background-color: rgba(74, 222, 128, 0.2); color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.45);")
        else:
            delta_badge.style("background-color: rgba(248, 113, 113, 0.2); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.45);")

    def refresh_all() -> None:
        nonlocal updating_ab
        dim = state["dimension"]
        spec = DIMENSIONS_BY_KEY[dim]
        filtered = filter_cohort_cases(
            cases,
            {
                "procedure": state["filter_procedure"] or None,
                "dg": state["filter_dg"] or None,
                "pancreas_texture": state["filter_texture"] or None,
            },
        )
        groups = summarize_dimension(filtered, dim)
        cohort_count_badge.set_text(
            f"{len(filtered)} případů" if len(filtered) == len(cases) else f"filtr: {len(filtered)} / {len(cases)}"
        )
        source_caption.set_text(f"Zdroj extrakce: {spec.source} · hodnocení Clavien–Dindo (0–V)")

        total_n = len(filtered)
        no_c = sum(1 for c in filtered if c.grade_score == 0)
        any_c = total_n - no_c
        sev_c = sum(1 for c in filtered if c.grade_score >= 3)
        iiib_c = sum(1 for c in filtered if c.grade_score == 4)
        total_sub = "celý dataset" if total_n == len(cases) else f"z {len(cases)} ({total_n / len(cases) * 100:.0f} %)"
        kpi_host.clear()
        with kpi_host:
            kpi_items = (
                ("Celkem případů", str(total_n), total_sub, "text-[#ebf1f9]", "Počet pacientů zahrnutých v aktuálním výběru/filtru."),
                ("Bez komplikací (0)", f"{(no_c / total_n * 100):.1f} %" if total_n else "—", f"n = {no_c}", "text-[#4ade80]", "CDC 0: normální pooperační průběh bez odchylek vyžadujících léčbu."),
                ("Jakákoliv (≥ I)", f"{(any_c / total_n * 100):.1f} %" if total_n else "—", f"n = {any_c}", "text-[#68b5f0]", "CDC I–V: jakákoliv zaznamenaná pooperační komplikace."),
                ("Závažné (≥ IIIa)", f"{(sev_c / total_n * 100):.1f} %" if total_n else "—", f"n = {sev_c}", "text-[#fbbf24]", "CDC IIIa–V: komplikace vyžadující intervenci, intenzivní péči (JIP/ARO) nebo vedoucí k úmrtí."),
                ("Stupeň IIIb", f"{(iiib_c / total_n * 100):.1f} %" if total_n else "—", f"n = {iiib_c}", "text-[#fb923c]", "CDC IIIb: komplikace vyžadující intervenci v celkové anestezii (např. relaparotomie)."),
            )
            for title, val, sub, color_cls, tip in kpi_items:
                with ui.element("div").classes(
                    "fnb-box rounded-lg border border-[#4d617e] bg-[#243042] px-3 py-2 flex flex-col gap-0.5 cursor-help"
                ):
                    ui.label(title).classes("text-[11px] text-[#b3c3d9] truncate")
                    ui.label(val).classes(f"text-base font-bold tabular-nums {color_cls}")
                    ui.label(sub).classes("text-[11px] text-[#b3c3d9] tabular-nums")
                    ui.tooltip(tip).props("delay=300")

        group_names = [g.value for g in groups]
        updating_ab = True
        try:
            select_a.options = group_names
            select_b.options = group_names
            if state["group_a"] not in group_names:
                state["group_a"] = group_names[0] if group_names else ""
            if state["group_b"] not in group_names or state["group_b"] == state["group_a"]:
                state["group_b"] = group_names[1] if len(group_names) > 1 else state["group_a"]
            select_a.set_value(state["group_a"] or None)
            select_b.set_value(state["group_b"] or None)
            select_a.update()
            select_b.update()
        finally:
            updating_ab = False

        refresh_comparison_banner(groups)

        # Update EChart
        categories = [f"{g.value} (n={g.n})" for g in groups]
        series = []
        for idx, grade in enumerate(DINDO_GRADES):
            series.append(
                {
                    "name": f"CDC {grade}",
                    "type": "bar",
                    "stack": "total",
                    "barMaxWidth": 34,
                    "itemStyle": {"color": DINDO_COLORS[idx]},
                    "data": [round(g.grade_counts[idx] / g.n * 100.0, 1) if g.n else 0.0 for g in groups],
                }
            )
        chart.options.clear()
        chart.options.update(
            {
                "backgroundColor": "transparent",
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "legend": {
                    "type": "scroll",
                    "top": 0,
                    "textStyle": {"color": "#e2e8f0", "fontSize": 13},
                },
                "grid": {"left": 16, "right": 24, "top": 40, "bottom": 16, "containLabel": True},
                "xAxis": {
                    "type": "value",
                    "max": 100,
                    "axisLabel": {"color": "#cbd5e1", "fontSize": 13, "formatter": "{value}%"},
                    "splitLine": {"lineStyle": {"color": "rgba(77, 97, 126, 0.4)"}},
                },
                "yAxis": {
                    "type": "category",
                    "inverse": True,
                    "data": categories,
                    "axisLabel": {
                        "color": "#f8fafc",
                        "fontSize": 14,
                        "fontWeight": 500,
                        "width": 260,
                        "margin": 12,
                        "overflow": "truncate",
                    },
                },
                "series": series,
            }
        )
        chart.update()

        # Update table
        table_host.clear()
        with table_host:
            if not groups:
                ui.label("Žádné případy nevyhovují zvolenému filtru.").classes("text-xs text-[#b3c3d9]")
                return
            cols = "w-full grid grid-cols-[minmax(10rem,1fr)_3.5rem_5.5rem_5.5rem_6rem_5.5rem] items-center gap-2 px-3 py-2"
            with ui.element("div").classes(
                f"{cols} rounded-lg bg-[#314056] border border-[#4d617e] text-[11px] font-semibold text-[#b3c3d9]"
            ):
                ui.label(spec.label)
                ui.label("n").classes("text-right")
                ui.label("Bez komp. (0)").classes("text-right")
                ui.label("Jakákoliv (≥ I)").classes("text-right")
                ui.label("Závažné (≥ IIIa)").classes("text-right")
                ui.label("Stupeň IIIb").classes("text-right")
            for g in groups:
                with ui.element("div").classes(
                    f"{cols} rounded-lg bg-[#243042] border border-[#4d617e]/60 text-xs text-[#ebf1f9]"
                ):
                    ui.label(g.value).classes("font-medium truncate")
                    ui.label(str(g.n)).classes("text-right tabular-nums text-[#b3c3d9]")
                    ui.label(f"{g.no_comp_pct:.1f} %").classes("text-right tabular-nums text-[#4ade80]")
                    ui.label(f"{g.any_comp_pct:.1f} %").classes("text-right tabular-nums")
                    ui.label(f"{g.severe_pct:.1f} %").classes("text-right tabular-nums text-[#fbbf24] font-semibold")
                    ui.label(f"{g.iiib_pct:.1f} %").classes("text-right tabular-nums text-[#fb923c] font-semibold")

    def on_dim_change(e: events.ValueChangeEventArguments) -> None:
        state["dimension"] = str(e.value or "transection_tool")
        state["group_a"] = ""
        state["group_b"] = ""
        refresh_all()

    def on_metric_change(e: events.ValueChangeEventArguments) -> None:
        state["metric"] = str(e.value or "iiib")
        refresh_all()

    def on_filter_change(key: str) -> Callable[[events.ValueChangeEventArguments], None]:
        def _handler(e: events.ValueChangeEventArguments) -> None:
            state[key] = str(e.value or "")
            refresh_all()
        return _handler

    def on_ab_change(key: str) -> Callable[[events.ValueChangeEventArguments], None]:
        def _handler(e: events.ValueChangeEventArguments) -> None:
            if updating_ab:
                return
            state[key] = str(e.value or "")
            filtered = filter_cohort_cases(
                cases,
                {
                    "procedure": state["filter_procedure"] or None,
                    "dg": state["filter_dg"] or None,
                    "pancreas_texture": state["filter_texture"] or None,
                },
            )
            refresh_comparison_banner(summarize_dimension(filtered, state["dimension"]))
        return _handler

    dim_select.on_value_change(on_dim_change)
    metric_select.on_value_change(on_metric_change)
    proc_filter.on_value_change(on_filter_change("filter_procedure"))
    dg_filter.on_value_change(on_filter_change("filter_dg"))
    tex_filter.on_value_change(on_filter_change("filter_texture"))
    select_a.on_value_change(on_ab_change("group_a"))
    select_b.on_value_change(on_ab_change("group_b"))

    refresh_all()
    return refresh_all


@ui.page("/login")
def login_page() -> None:
    app.storage.user.pop("authenticated", None)
    ui.add_css(PAGE_CSS)
    ui.add_head_html(
        "<script>"
        "if (localStorage.getItem('fnb-theme') === 'light') document.documentElement.classList.add('light-mode');"
        "</script>"
    )

    def try_login() -> None:
        if verify_password(password_input.value or ""):
            app.storage.user["authenticated"] = True
            ui.navigate.to("/")
            return
        ui.notify("Neplatné heslo.", type="negative")

    with ui.element("div").classes("min-h-screen w-full flex items-center justify-center p-4"):
        with ui.card().classes(
            "fnb-box w-full max-w-sm gap-4 rounded-xl border border-[#4d617e] bg-[#243042] p-6 text-[#ebf1f9]"
        ):
            with ui.row(wrap=False).classes("items-center gap-3"):
                with ui.element("span").classes(
                    "w-10 h-10 rounded-lg bg-[#0b2265] border border-[#68b5f0]/60 text-[#68b5f0] "
                    "flex items-center justify-center shrink-0"
                ):
                    ui.icon("lock", size="20px")
                with ui.column().classes("gap-0.5"):
                    ui.label("Komplikace mezi řádky").classes("text-base font-bold text-[#ebf1f9]")
                    ui.label("FN Brno · Přihlášení").classes("text-xs text-[#b3c3d9]")

            password_input = ui.input(
                "Heslo", password=True, password_toggle_button=True
            ).props("outlined dense autofocus autocomplete=current-password").classes("w-full")
            with password_input:
                ui.tooltip(f"Heslo: {AUTH_PASS}").props("delay=200")
            password_input.on("keydown.enter", try_login)

            ui.button("Přihlásit se", icon="login", color=None, on_click=try_login).props(
                "unelevated no-caps"
            ).classes("w-full h-10 rounded-lg bg-[#68b5f0] text-[#0c1220] font-bold text-sm hover:bg-[#9ed2f6]")


@ui.page("/")
def home() -> RedirectResponse | None:
    if not app.storage.user.pop("authenticated", False):
        return RedirectResponse("/login")
    ui.add_css(PAGE_CSS)
    ui.add_head_html(f"<script>{TIMELINE_PAN_JS}</script>")
    ui.add_head_html(f"<script>{DOCUMENT_HIGHLIGHTS_JS}</script>")
    ui.add_head_html(f"<script>{FONT_SCALE_JS}</script>")
    ui.add_head_html(f"<script>{WALKTHROUGH_JS}</script>")
    ui.add_head_html(f"<script>{I18N_JS}</script>")
    ui.add_head_html(
        "<script>"
        "if (localStorage.getItem('fnb-theme') === 'light') document.documentElement.classList.add('light-mode');"
        "if (localStorage.getItem('fnb-watermark') === '1') document.documentElement.classList.add('fnb-watermark');"
        "(() => {"
        "  let wasLost = false;"
        "  let dismiss;"
        "  const sync = () => {"
        "    const popup = document.getElementById('popup');"
        "    const lost = Boolean(popup && popup.getAttribute('aria-hidden') === 'false');"
        "    const pill = document.querySelector('[data-fnb-server-pill]');"
        "    const label = document.querySelector('[data-fnb-server-label]');"
        "    if (pill) pill.dataset.offline = String(lost);"
        "    if (label) label.textContent = lost ? 'Přerušeno' : 'Spojeno';"
        "    if (lost === wasLost) return;"
        "    wasLost = lost;"
        "    dismiss?.();"
        "    dismiss = Quasar.Notify.create({"
        "      message: lost ? 'Spojení přerušeno' : 'Spojení obnoveno',"
        "      caption: lost ? 'Zkouším se znovu připojit…' : undefined,"
        "      icon: lost ? 'cloud_off' : 'cloud_done',"
        "      color: lost ? 'blue-grey-9' : 'positive',"
        "      timeout: lost ? 0 : 3000,"
        "      position: 'bottom',"
        "      group: false,"
        "      attrs: { role: 'status' },"
        "    });"
        "  };"
        "  const attach = () => {"
        "    const popup = document.getElementById('popup');"
        "    if (!popup) return setTimeout(attach, 250);"
        "    new MutationObserver(sync).observe(popup, { attributes: true, attributeFilter: ['aria-hidden'] });"
        "    sync();"
        "  };"
        "  if (document.readyState === 'loading') window.addEventListener('DOMContentLoaded', attach); else attach();"
        "})();"
        "</script>"
    )

    client = ui.context.client
    try:
        loopback_hosts = {"127.0.0.1", "::1", "localhost"}
        allow_local_xml_path = client.ip in loopback_hosts and client.request.url.hostname in loopback_hosts
    except RuntimeError:
        allow_local_xml_path = False
    cases: list[CaseItem] = discover_cases()
    patients_cache: dict[str, TimelinePatient] = {}
    demo_patients: dict[str, TimelinePatient] = {}
    current_patient: TimelinePatient | None = None
    refresh_workspace_report: Callable[[int | None], None] | None = None
    active_step: Literal["load", "workspace", "cohorts"] = "load"
    is_loading = False
    cohorts_loading = False
    current_lang: Literal["cs", "en"] = "cs"
    refresh_cohorts_view: Callable[[], None] | None = None
    wt_active = False
    wt_mode: Literal["demo", "real"] = "demo"
    wt_steps: list[WalkthroughStep] = []
    wt_index = 0
    wt_completed_tasks: defaultdict[int, set[str]] = defaultdict(set)

    def update_page_back() -> None:
        step = wt_current_step()
        guide_back = step is not None and step.id == "back_to_cases"
        page_back_button.set_enabled(active_step in ("workspace", "cohorts") and (not wt_active or guide_back))

    def update_chrome() -> None:
        has_data = current_patient is not None
        visible_patient = current_patient if active_step == "workspace" else None
        update_page_back()
        patient_dot.style(f"background-color: {'#4ade80' if visible_patient is not None else '#fbbf24'}")
        if visible_patient is not None:
            patient_pill_text.set_text(f"{visible_patient.case_id} · {len(visible_patient.documents)} zpráv")
            patient_pill_text.classes(replace="truncate text-[#ebf1f9] font-medium")
        else:
            patient_pill_text.set_text("Pacient nenačten")
            patient_pill_text.classes(replace="truncate text-[#b3c3d9] font-medium")

        sidebar_source_path.set_text("lokální XML" if current_patient and current_patient.source_kind == "xml" else "data / server")
        sidebar_sync_time.set_text(datetime.now().strftime("%H:%M"))

        # Step 1 button
        s1_active = active_step == "load"
        step1_btn.props["data-locked"] = "false"
        step1_btn.style(
            f"background-color: {'#0b2265' if s1_active else 'transparent'}; "
            f"border: 1px solid {'rgba(104,181,240,0.5)' if s1_active else 'transparent'}; "
            f"color: {'#ebf1f9' if s1_active else '#b3c3d9'};"
        )
        badge1.style(
            f"background-color: {'#68b5f0' if s1_active else '#3a4b64'}; "
            f"color: {'#0c1220' if s1_active else '#b3c3d9'};"
        )

        # Step 2 button
        s2_locked = not has_data
        s2_active = active_step == "workspace"
        step2_btn.props["data-locked"] = "true" if s2_locked else "false"
        step2_btn.props["title"] = "Nejprve vyberte pacienta." if s2_locked else None
        step2_btn.style(
            f"background-color: {'#0b2265' if s2_active else 'transparent'}; "
            f"border: 1px solid {'rgba(104,181,240,0.5)' if s2_active else 'transparent'}; "
            f"color: {'#ebf1f9' if s2_active else '#b3c3d9'}; "
            f"opacity: {'0.45' if s2_locked else '1'}; cursor: {'not-allowed' if s2_locked else 'pointer'};"
        )
        badge2.style(
            f"background-color: {'#68b5f0' if s2_active else '#3a4b64'}; "
            f"color: {'#0c1220' if s2_active else '#b3c3d9'};"
        )
        lock2.set_visibility(s2_locked)

        # Step 3 Save button
        s3_locked = not has_data
        step3_btn.props["data-locked"] = "true" if s3_locked else "false"
        if s3_locked:
            step3_btn.style(
                "background-color: transparent; border: 1px solid transparent; color: #b3c3d9; opacity: 0.45; cursor: not-allowed;"
            )
            badge3.style("background-color: #3a4b64; color: #b3c3d9;")
        else:
            step3_btn.style(
                "background-color: rgba(16, 185, 129, 0.18); border: 1px solid rgba(52, 211, 153, 0.5); "
                "color: #a7f3d0; opacity: 1; cursor: pointer;"
            )
            badge3.style("background-color: #34d399; color: #064e3b;")
        lock3.set_visibility(s3_locked)

        # Top dashboard tabs (Seznam pacientů | Srovnání metod CDC)
        cohorts_active = active_step == "cohorts"
        dashboard_tabs_bar.set_visibility(active_step in ("load", "cohorts"))
        tab_patients_btn.style(
            f"background-color: {'#0b2265' if active_step == 'load' else 'transparent'}; "
            f"border: 1px solid {'rgba(104,181,240,0.65)' if active_step == 'load' else 'transparent'}; "
            f"color: {'#ebf1f9' if active_step == 'load' else '#b3c3d9'};"
        )
        tab_cohorts_btn.style(
            f"background-color: {'#0b2265' if cohorts_active else 'transparent'}; "
            f"border: 1px solid {'rgba(104,181,240,0.65)' if cohorts_active else 'transparent'}; "
            f"color: {'#ebf1f9' if cohorts_active else '#b3c3d9'};"
        )

    async def load_cohorts_view() -> None:
        nonlocal cohorts_loading, refresh_cohorts_view
        if cohorts_loading:
            return
        cohorts_loading = True
        cohorts_host.clear()
        with cohorts_host:
            with ui.row().classes("w-full items-center justify-center gap-3 p-10 text-sm text-[#b3c3d9]"):
                ui.spinner(size="sm", color="light-blue-4")
                ui.label("Načítám metadata operací (OPE.Protokol) a stupně CDC…")
        try:
            loaded_cases = await run.io_bound(load_cohort_cases, DATA_DIR, SAVED_REVIEWS_DIR)
            if not client.is_deleted:
                refresh_cohorts_view = render_cohort_comparison(cohorts_host, loaded_cases, get_lang=lambda: current_lang)
                if wt_active:
                    ui.timer(0.15, wt_sync_overlay, once=True)
        finally:
            cohorts_loading = False

    def select_step(step: Literal["load", "workspace", "cohorts"], *, from_walkthrough: bool = False) -> None:
        nonlocal active_step
        if wt_active and not from_walkthrough:
            ui.notify("Během průvodce postupujte podle zvýrazněného kroku, nebo průvodce ukončete.", type="info")
            return
        if step == "workspace" and current_patient is None:
            ui.notify("Nejprve vyberte pacienta v kroku 1.", type="warning")
            return
        if (
            step != "workspace" and active_step == "workspace" and not from_walkthrough
            and current_patient is not None and current_patient.has_review_changes()
        ):
            save_review_desc.set_text("V případu máte neuložené změny.")
            save_dialog.open()
            return
        active_step = step
        view_load.set_visibility(step == "load")
        view_workspace.set_visibility(step == "workspace")
        view_cohorts.set_visibility(step == "cohorts")
        timeline_panel.set_visibility(step == "workspace")
        update_chrome()
        if step == "cohorts":
            ui.timer(0.01, load_cohorts_view, once=True)

    async def run_batch_inference(patient: TimelinePatient) -> None:
        """Predict the case before showing its grade and filling in earlier reports."""
        if all(is_empty_report(entry.record) for entry in patient.documents):
            return
        batch_stage.set_text("Připojování k inferenčnímu serveru…")
        remote = await run.io_bound(get_remote_model)
        if remote is not None:
            await run_remote_inference(patient, remote)
        else:
            await run_latest_local_inference(patient)

    async def infer_local_report(patient: TimelinePatient, index: int) -> "InferenceResult":
        records = [entry.record for entry in patient.documents[:index + 1]]
        result, spans = await run.io_bound(predict_local_report, records)
        entry = patient.documents[index]
        if not is_preoperative(entry.record):
            entry.set_prediction(result, spans)
        return result

    async def run_latest_local_inference(patient: TimelinePatient) -> None:
        text_indices = [index for index, entry in enumerate(patient.documents) if not is_empty_report(entry.record)]
        if not text_indices:
            return
        if not CHECKPOINT.is_file():
            LOGGER.warning("Checkpoint %s not found and inference server unavailable; skipping inference", CHECKPOINT)
            return
        try:
            batch_stage.set_text("Načítání lokálního AI modelu…")
            await run.io_bound(get_local_model)
        except Exception:
            LOGGER.exception("Failed to load the local model for case %s", patient.case_id)
            ui.notify("AI predikce se nezdařila — zprávy byly načteny bez predikce.", type="warning")
            return

        patient.initial_report_index = text_indices.pop()
        patient.pending_local_reports = [
            index for index in text_indices if not is_preoperative(patient.documents[index].record)
        ]
        batch_stage.set_text("Výpočet lokální AI predikce pro poslední zprávu…")
        try:
            result = await infer_local_report(patient, patient.initial_report_index)
            patient.set_case_prediction(result)
        except Exception:
            LOGGER.exception("Latest report inference failed for case %s", patient.case_id)
            ui.notify("AI predikce poslední zprávy se nezdařila.", type="warning")

    async def run_pending_local_reports(patient: TimelinePatient) -> None:
        # Reopening a cached case can render a new view while its previous worker finishes a report.
        if not patient.pending_local_reports or any(entry.is_analyzing for entry in patient.documents):
            return
        while patient.pending_local_reports and current_patient is patient and not is_loading and not client.is_deleted:
            index = patient.pending_local_reports.pop()
            entry = patient.documents[index]
            entry.is_analyzing = True
            if refresh_workspace_report is not None:
                refresh_workspace_report(index)
            try:
                await infer_local_report(patient, index)
            except Exception:
                LOGGER.exception("Local inference failed for case %s, report %s", patient.case_id, entry.record.index)
            finally:
                entry.is_analyzing = False
                if current_patient is patient and refresh_workspace_report is not None and not client.is_deleted:
                    refresh_workspace_report(index)

    async def run_remote_inference(patient: TimelinePatient, model: "RemoteInferencer") -> None:
        """Predict the case and each report from the history through its final character."""
        text, offsets = merge_document_text((entry.record.date_start, entry.record.content) for entry in patient.documents)
        try:
            batch_stage.set_text("Výpočet AI predikcí pro celý případ…")
            case_result = await run.io_bound(model.predict, text)
        except Exception:
            LOGGER.exception("Batch inference failed for case %s", patient.case_id)
            ui.notify("AI predikce se nezdařila — zprávy byly načteny bez predikce.", type="warning")
            return

        patient.set_case_prediction(case_result)
        report_indices = [
            index for index, (entry, (start, end)) in enumerate(zip(patient.documents, offsets, strict=True))
            if start < end and not is_preoperative(entry.record)
        ]
        if report_indices and offsets[report_indices[-1]][1] == len(text):
            index = report_indices.pop()
            patient.documents[index].set_prediction(case_result, spans_in_report(case_result, offsets[index]))

        for batch_start in range(0, len(report_indices), REMOTE_REPORT_BATCH_SIZE):
            if client.is_deleted:
                return
            indices = report_indices[batch_start:batch_start + REMOTE_REPORT_BATCH_SIZE]
            batch_stage.set_text(
                f"Výpočet AI predikcí pro zprávy {batch_start + 1}–{batch_start + len(indices)} z {len(report_indices)}…"
            )
            # Each offset ends at the report itself, before any separator or later report.
            prefixes = [text[:offsets[index][1]] for index in indices]
            try:
                results = await run.io_bound(model.predict_batch, prefixes)
            except Exception:
                LOGGER.exception("Report inference failed for case %s", patient.case_id)
                ui.notify("Některé zprávy se nepodařilo analyzovat.", type="warning")
                return
            for index, result in zip(indices, results, strict=True):
                patient.documents[index].set_prediction(result, spans_in_report(result, offsets[index]))

    def present_patient(patient: TimelinePatient) -> None:
        nonlocal current_patient, refresh_workspace_report
        current_patient = patient
        if patient.review_baseline is None:
            patient.review_baseline = patient.review_edits()
        workspace_host.clear()
        timeline_panel.clear()
        with workspace_host:
            refresh_workspace_report = render_patient(
                patient,
                timeline_panel,
                on_timeline_click=wt_opened_timeline_report if wt_active else None,
                on_highlight_edit=lambda operation: wt_complete_task(f"highlight_{operation}"),
                on_grade_change=lambda: wt_complete_task("grade_change"),
                on_legend_open=lambda: wt_complete_task("open_legend"),
            )
        select_step("workspace", from_walkthrough=True)

    async def open_patient_batch(
        case_id: str,
        records: list[DocumentRecord],
        source_kind: Literal["server", "xml"],
    ) -> None:
        nonlocal is_loading, wt_steps
        if is_loading or (wt_active and wt_mode == "demo"):
            return
        is_loading = True
        batch_progress_box.set_visibility(True)
        batch_stage.set_text(f"Načítání všech zpráv pro {case_id}…")
        try:
            if case_id in patients_cache and source_kind == "server":
                patient = patients_cache[case_id]
            else:
                patient = TimelinePatient(
                    case_id=case_id,
                    source_documents=records,
                    source_kind=source_kind,
                    documents=[TimelineDocument(record=r) for r in records],
                )
                patient.review_baseline = load_patient_review(patient) or patient.review_edits()
                patient.restore_manual_edits()
                await run_batch_inference(patient)
                if source_kind == "server":
                    patients_cache[case_id] = patient

            if client.is_deleted:
                return
            present_patient(patient)
            step = wt_current_step()
            if step is not None and step.id == "load_case":
                wt_steps = build_walkthrough_steps(
                    "real", include_highlights=any(not is_empty_report(entry.record) for entry in patient.documents),
                )
                wt_completed_tasks.clear()
                if not patient.documents:
                    wt_completed_tasks[wt_index + 1].add("timeline_click")
                wt_complete_task("load_case", auto_advance=True)
        finally:
            is_loading = False
            batch_progress_box.set_visibility(False)
        await run_pending_local_reports(patient)

    def open_demo_patient(item: CaseItem) -> None:
        step = wt_current_step()
        if step is None or step.id != "load_case" or step.demo_case_id != item.case_id:
            return
        patient = demo_patients.get(item.case_id)
        if patient is None:
            try:
                patient = build_synthetic_demo_patient(item)
            except (OSError, ArrowException, TypeError, ValueError):
                LOGGER.exception("Failed to load synthetic case %s", item.case_id)
                ui.notify(f"Ukázkový případ {item.case_id} se nepodařilo načíst.", type="negative")
                return
            demo_patients[item.case_id] = patient
        present_patient(patient)
        wt_complete_task("load_case", auto_advance=True)

    async def load_case_item(item: CaseItem) -> None:
        try:
            records = await run.io_bound(load_case_documents, item)
        except (OSError, ParseError, TypeError, ValueError):
            LOGGER.exception("Failed to load case %s", item.case_id)
            ui.notify(f"Případ {item.case_id} se nepodařilo načíst.", type="negative")
            return
        await open_patient_batch(item.case_id, records, "server")

    async def handle_xml_upload(event: events.MultiUploadEventArguments) -> None:
        await load_xml_files([(file.name, file.read) for file in event.files])

    async def load_xml_path() -> None:
        if not allow_local_xml_path or is_loading or (wt_active and wt_mode == "demo"):
            return
        value = (xml_path_input.value or "").strip().strip('"')
        if not value:
            return
        path = Path(value)
        if path.suffix.lower() != ".xml" or path.drive.startswith("\\\\"):
            ui.notify("Zadejte cestu k místnímu souboru XML.", type="warning")
            return

        async def read_path() -> bytes:
            return await run.io_bound(path.read_bytes)

        await load_xml_files([(path.name, read_path)])

    async def load_xml_files(files: Sequence[tuple[str, Callable[[], Awaitable[bytes]]]]) -> None:
        records: list[DocumentRecord] = []
        case_metadata: dict[str, str] = {}
        file_digests: list[bytes] = []
        for filename, read in sorted(files, key=lambda file: file[0].casefold()):
            try:
                raw = await read()
                bundle = await run.io_bound(parse_patient_xml, raw, filename)
            except (OSError, ParseError, ValueError):
                LOGGER.exception("Failed to load XML %s", filename)
                ui.notify(f"Nepodařilo se načíst XML soubor {filename}.", type="negative")
                return
            if not bundle.documents:
                ui.notify(f"XML soubor {filename} neobsahuje zprávy.", type="warning")
                return
            metadata = {"rc": bundle.rc}
            for key in ("op_start", "op_end", "DTPrijeti", "DTPropusteni"):
                metadata[key] = bundle.operation_attrs.get(key, "")
            for key, value in metadata.items():
                value = value.strip()
                if value and case_metadata.setdefault(key, value) != value:
                    ui.notify("Vyberte XML soubory ze stejného případu jednoho pacienta.", type="negative")
                    return
            records.extend(bundle.documents)
            file_digests.append(sha256(raw).digest())
        if not records:
            return
        for index, record in enumerate(records, start=1):
            record.index = index
        records.sort(key=lambda record: record.sort_key)
        case_id = Path(files[0][0]).stem if len(files) == 1 else (
            f"XML-{sha256(b''.join(sorted(file_digests))).hexdigest()[:12]}"
        )
        await open_patient_batch(case_id, records, "xml")

    def render_case_rows() -> None:
        def search_key(text: str) -> str:
            return "".join(char for char in text.casefold() if char.isalnum())

        demo_mode = wt_active and wt_mode == "demo"
        step = wt_current_step()
        if demo_mode:
            filtered = [c for c in cases if c.case_id in DEMO_CASES and c.source_label == "parquet_good_examples"]
        else:
            query = search_key(search_input.value or "")
            filtered = [
                c for c in cases
                if c.case_id not in DEMO_CASES
                and (query in search_key(c.case_id) or query in search_key(c.source_label))
            ]
        case_list_container.clear()
        activate_row_on_key = """(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                event.currentTarget.click();
            }
        }"""
        with case_list_container:
            if not filtered:
                ui.label("Žádný pacient neodpovídá filtru.").classes("p-4 text-xs text-[#b3c3d9]")
                return
            for item in filtered[:150]:
                target = demo_mode and step is not None and step.id == "load_case" and step.demo_case_id == item.case_id
                with ui.element("div").classes(
                    f"{CASE_TABLE_COLUMNS} w-full px-4 py-2.5 border-b border-[#4d617e]/60"
                ) as row:
                    if target:
                        row.classes("bg-[#0b2265]/65 cursor-pointer").props('data-wt-target="demo-row"')
                        row.on("click", lambda _, c=item: open_demo_patient(c))
                    elif not demo_mode:
                        row.classes("hover:bg-[#3a4b64] transition-colors cursor-pointer").props('data-wt-click="case-row"')
                        row.on("click", lambda _, c=item: load_case_item(c))
                    if target or not demo_mode:
                        row.props('role="button" tabindex="0"').on("keydown", js_handler=activate_row_on_key)
                    with ui.row(wrap=False).classes("items-center gap-2 min-w-0"):
                        ui.icon("chevron_right", size="28px").classes("shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
                        with ui.column().classes("min-w-0 gap-0"):
                            ui.label(item.case_id).classes("font-mono text-xs font-semibold text-[#ebf1f9] truncate")
                            if demo_mode:
                                ui.label(DEMO_CASES[item.case_id].summary).classes("text-xs text-[#b3c3d9]")
                    ui.label(item.last_report_at).classes("text-xs tabular-nums whitespace-nowrap text-[#b3c3d9]")
                    ui.label("—" if demo_mode else last_save_timestamp(item.case_id)).classes(
                        "text-xs tabular-nums whitespace-nowrap text-[#b3c3d9]"
                    )

    def refresh_case_list() -> None:
        nonlocal cases
        cases = discover_cases()
        render_case_rows()
        update_chrome()

    def review_to_save() -> TimelinePatient | None:
        if is_loading:
            ui.notify("Počkejte na dokončení AI predikce.", type="info")
            return None
        if wt_active:
            step = wt_current_step()
            if step is None or step.id != "save_changes":
                ui.notify("Uložení změn proběhne až v posledním kroku průvodce.", type="info")
                return None
        if current_patient is None:
            ui.notify("Nejprve vyberte pacienta v kroku 1.", type="warning")
        return current_patient

    def request_save() -> None:
        patient = review_to_save()
        if patient is None:
            return
        if not patient.is_demo and not patient.has_review_changes():
            if wt_active:
                wt_complete_task("save_review")
                if wt_index < len(wt_steps) - 1:
                    wt_go(1)
                else:
                    wt_stop(completed=True)
            else:
                ui.notify("Žádné nové změny k uložení.", type="info")
            return
        save_review_desc.set_text(
            "Vyzkoušíte si uložení ukázkového případu nanečisto."
            if patient.is_demo else f"Chcete uložit případ {patient.case_id} a vrátit se na seznam?"
        )
        save_dialog.open()

    def confirm_save() -> None:
        if not save_dialog.value:
            return
        patient = review_to_save()
        if patient is None:
            return
        if patient.is_demo:
            message = "Ukázkové uložení dokončeno."
        else:
            try:
                saved_path = save_patient_review(patient)
            except OSError:
                LOGGER.exception("Failed to save review for %s", patient.case_id)
                ui.notify("Nepodařilo se uložit změny na disk.", type="negative")
                return
            message = f"Případ {patient.case_id} uložen do {saved_path.name}."
        patient.review_baseline = patient.review_edits()
        save_dialog.close()
        if wt_active:
            ui.notify(message, type="positive", classes="review-success-toast")
            wt_complete_task("save_review")
            if wt_index < len(wt_steps) - 1:
                wt_go(1)
                return
            wt_stop(completed=True, completion_message=f"Průvodce dokončen. {message}")
        else:
            render_case_rows()
            ui.notify(message, type="positive", classes="review-success-toast")
        select_step("load")

    def discard_and_leave() -> None:
        if not save_dialog.value:
            return
        if current_patient is not None:
            current_patient.restore_manual_edits()
            # Keep computed results available in this session after declining to save them.
            current_patient.review_baseline = current_patient.review_edits()
            if refresh_workspace_report is not None:
                refresh_workspace_report(None)
        save_dialog.close()
        if wt_active:
            wt_complete_task("save_review")
            if wt_index < len(wt_steps) - 1:
                wt_go(1)
                return
            wt_stop()
        select_step("load")

    def wt_current_step() -> WalkthroughStep | None:
        if not wt_active or not wt_steps or not (0 <= wt_index < len(wt_steps)):
            return None
        return wt_steps[wt_index]

    def wt_sync_overlay() -> None:
        if client.is_deleted:
            return
        step = wt_current_step()
        if step is None:
            client.run_javascript("globalThis.walkthroughOverlay?.clear()")
            return
        selector_js = json.dumps(step.target_selector)
        placement_js = json.dumps(step.placement)
        completed = wt_completed_tasks[wt_index]
        click_selector, click_label, timeline_line = step.click_selector, step.click_label, step.timeline_line
        if timeline_line == "case":
            if "open_legend" in completed:
                timeline_line = "reports"
            else:
                click_selector, click_label = '[data-wt-click="timeline-legend"]', "Otevřete legendu"
        if step.id == "timeline" and "timeline_click" in completed and timeline_line != "case":
            click_selector = None
        if step.id == "highlight_remove" and "highlight_remove" in completed:
            click_selector = None
        click_sel_js = json.dumps(click_selector)
        click_lbl_js = json.dumps(click_label)
        alt_sel_js = json.dumps(step.alt_click_selector)
        alt_lbl_js = json.dumps(step.alt_click_label)
        timeline_line_js = json.dumps(timeline_line)
        client.run_javascript(
            f"globalThis.walkthroughOverlay?.highlight({selector_js}, {placement_js}, {click_sel_js}, "
            f"{click_lbl_js}, {alt_sel_js}, {alt_lbl_js}, {timeline_line_js})"
        )

    def wt_render_board() -> None:
        if wt_active:
            sidebar_el.classes(
                replace="wt-sidebar wt-sidebar-active fnb-box w-full lg:w-72 rounded-xl border border-[#68b5f0]/75 bg-[#2a374b] p-3 flex flex-col no-wrap justify-between gap-4 shrink-0"
            )
        else:
            sidebar_el.classes(
                replace="wt-sidebar fnb-box w-full lg:w-56 rounded-xl border border-[#4d617e] bg-[#2a374b] p-3 flex flex-col no-wrap justify-between gap-4 shrink-0"
            )

        wt_board_header.set_visibility(wt_active)
        wt_board_header.clear()
        for stage_list in (wt_stage1_list, wt_stage2_list, wt_stage3_list, wt_stage4_list):
            stage_list.clear()
            stage_list.set_visibility(wt_active)

        step = wt_current_step()
        if not wt_active or step is None:
            return

        total = len(wt_steps)
        pct = int(100 * (wt_index + 1) / total)
        mode_label = (
            f"Ukázka · {step.demo_case_id}"
            if step.demo_case_id
            else ("Ukázka · Analýza" if wt_mode == "demo" else "Reálná data")
        )

        with wt_board_header:
            with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                with ui.row(wrap=False).classes("items-center gap-1.5 min-w-0"):
                    ui.icon("explore", size="16px").classes("text-[#22d3ee] shrink-0")
                    ui.label("Průvodce").classes("text-xs font-bold uppercase tracking-wider text-[#22d3ee] truncate")
                ui.button("Ukončit", color=None, on_click=lambda: wt_stop(completed=False)).props(
                    "flat dense no-caps"
                ).classes("px-2 py-0.5 rounded border border-[#4d617e] bg-[#243042] text-[11px] text-[#b3c3d9]")
            with ui.row(wrap=False).classes("w-full items-center justify-between text-[11px] text-[#b3c3d9]"):
                ui.label(mode_label).classes("font-medium text-[#ebf1f9]")
                ui.label(f"Krok {wt_index + 1} / {total}").classes("font-mono tabular-nums")
            with ui.element("div").classes("w-full h-1.5 rounded-full bg-[#243042] overflow-hidden"):
                ui.element("div").classes("h-full rounded-full bg-[#22d3ee]").style(f"width: {pct}%")

        stage_containers = {1: wt_stage1_list, 2: wt_stage2_list, 3: wt_stage3_list, 4: wt_stage4_list}
        for idx, s in enumerate(wt_steps):
            # Stage 3 already has the "3. Uložit změny" button directly above it.
            if s.stage == 3:
                continue
            if s.stage != 4 and s.demo_case_id != step.demo_case_id:
                continue
            is_current = idx == wt_index
            is_done = idx < wt_index
            with stage_containers[s.stage]:
                card_cls = (
                    "w-full rounded-lg border px-2.5 py-1.5 flex items-center gap-2 "
                    + (
                        "border-[#68b5f0] bg-[#0b2265]/80 text-[#ebf1f9]"
                        if is_current
                        else "border-[#4d617e]/60 bg-[#243042]/60 text-[#b3c3d9]"
                    )
                )
                with ui.element("div").classes(card_cls):
                    if is_done:
                        ui.icon("check_circle", size="15px").classes("text-[#4ade80] shrink-0")
                    elif is_current:
                        ui.icon("radio_button_checked", size="15px").classes("text-[#22d3ee] shrink-0")
                    else:
                        ui.icon("radio_button_unchecked", size="15px").classes("text-[#6b7a90] shrink-0")
                    ui.label(f"{idx + 1}. {s.short_title}").classes(
                        "text-xs truncate " + ("font-semibold text-[#ebf1f9]" if is_current else "font-normal")
                    )

    def wt_render_popover() -> None:
        step = wt_current_step()
        wt_popover.set_visibility(wt_active and step is not None)
        wt_popover.clear()
        if not wt_active or step is None:
            return
        if step.target_selector == '[data-wt-target="document"]':
            wt_popover.classes("lg:max-w-72")
        else:
            wt_popover.classes(remove="lg:max-w-72")

        completed = wt_completed_tasks[wt_index]
        can_advance = step_requirements_met(step, completed)
        is_last = wt_index == len(wt_steps) - 1

        with wt_popover:
            with ui.row(wrap=False).classes("w-full items-start justify-between gap-2"):
                with ui.row(wrap=False).classes("items-center gap-2 min-w-0"):
                    ui.label(f"{wt_index + 1}/{len(wt_steps)}").classes(
                        "px-2 py-0.5 rounded-full bg-[#0b2265] border border-[#68b5f0]/60 text-[11px] font-bold text-[#68b5f0] shrink-0"
                    )
                    ui.label(step.title).classes("text-sm font-bold text-[#ebf1f9] leading-tight")
                ui.button(icon="close", color=None, on_click=lambda: wt_stop(completed=False)).props(
                    'flat dense round size=xs aria-label="Ukončit průvodce" title="Ukončit průvodce"'
                ).classes("text-[#b3c3d9]")

            ui.label(step.description).classes("text-xs leading-relaxed text-[#ebf1f9]")

            if step.tasks:
                with ui.column().classes("w-full gap-1.5 rounded-lg border border-[#4d617e] bg-[#243042]/80 p-2.5"):
                    for task in step.tasks:
                        done = task.key in completed
                        with ui.row(wrap=False).classes("w-full items-start justify-between gap-2"):
                            with ui.row(wrap=False).classes("items-start gap-2 min-w-0"):
                                ui.icon(
                                    "check_box" if done else "check_box_outline_blank",
                                    size="18px",
                                ).classes(("text-[#4ade80]" if done else "text-[#68b5f0]") + " shrink-0 mt-0.5")
                                ui.label(task.label).classes(
                                    "text-xs leading-snug "
                                    + ("line-through text-[#8796ab]" if done else "text-[#ebf1f9] font-medium")
                                )
                            badge_text = "Hotovo" if done else ("Povinné" if task.required else "Volitelné")
                            badge_cls = (
                                "bg-emerald-500/20 border-emerald-400/40 text-[#4ade80]"
                                if done
                                else (
                                    "bg-amber-500/20 border-amber-400/40 text-amber-300"
                                    if task.required
                                    else "bg-[#314056] border-[#4d617e] text-[#b3c3d9]"
                                )
                            )
                            ui.label(badge_text).classes(
                                f"px-1.5 py-0.5 rounded border text-[10px] font-semibold shrink-0 {badge_cls}"
                            )

            with ui.row(wrap=False).classes("w-full items-center justify-between gap-2 pt-1"):
                if wt_index > 0:
                    ui.button("Zpět", icon="arrow_back", color=None, on_click=lambda: wt_go(-1)).props(
                        "flat dense no-caps"
                    ).classes("px-2.5 py-1 rounded-lg border border-[#4d617e] bg-[#243042] text-xs text-[#ebf1f9]")
                else:
                    ui.element("div")

                if not is_last:
                    next_btn = ui.button(
                        "Další", icon="arrow_forward", color=None, on_click=lambda: wt_go(1)
                    ).props("unelevated dense no-caps").classes(
                        "px-3.5 py-1.5 rounded-lg text-xs font-semibold "
                        + (
                            "bg-[#68b5f0] text-[#0c1220]"
                            if can_advance
                            else "bg-[#3a4b64] text-[#8796ab] opacity-60 cursor-not-allowed"
                        )
                    )
                    if not can_advance:
                        next_btn.disable()
                        with next_btn:
                            ui.tooltip("Nejprve splňte povinný úkol výše — tento krok nelze přeskočit.").props("delay=200")
                elif can_advance:
                    ui.button(
                        "Dokončit", icon="check", color=None, on_click=lambda: wt_stop(completed=True)
                    ).props("unelevated dense no-caps").classes(
                        "px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-[#4ade80] text-[#0c1220]"
                    )

    def wt_refresh_all() -> None:
        update_page_back()
        wt_render_board()
        wt_render_popover()
        wt_sync_overlay()

    def wt_opened_timeline_report() -> None:
        step = wt_current_step()
        if step is None or step.id != "timeline":
            return
        if step.timeline_line == "case" and "open_legend" not in wt_completed_tasks[wt_index]:
            return
        wt_complete_task("timeline_click", auto_advance=True)

    def wt_complete_task(task_key: str, *, auto_advance: bool = False) -> None:
        nonlocal wt_index
        step = wt_current_step()
        if step is None or not any(task.key == task_key for task in step.tasks):
            return
        completed = wt_completed_tasks[wt_index]
        completed.add(task_key)
        if auto_advance and step_requirements_met(step, completed) and wt_index < len(wt_steps) - 1:
            wt_index += 1
        wt_refresh_all()

    def wt_go(delta: int) -> None:
        nonlocal wt_index
        step = wt_current_step()
        if step is None:
            return
        if delta > 0 and not step_requirements_met(step, wt_completed_tasks[wt_index]):
            ui.notify("Nejprve dokončete povinný úkol v tomto kroku.", type="warning")
            return
        target_index = wt_index + delta
        if not (0 <= target_index < len(wt_steps)):
            return
        wt_index = target_index
        next_step = wt_steps[wt_index]
        if next_step.id == "back_to_cases":
            wt_completed_tasks[wt_index].discard("back_to_cases")
        elif next_step.id == "timeline" and next_step.demo_case_id is not None:
            wt_completed_tasks[wt_index].discard("timeline_click")
        if next_step.stage == 1:
            select_step("load", from_walkthrough=True)
            render_case_rows()
        elif next_step.id == "cohorts":
            select_step("cohorts", from_walkthrough=True)
        elif next_step.demo_case_id is not None and current_patient is not demo_patients.get(next_step.demo_case_id):
            present_patient(demo_patients[next_step.demo_case_id])
        elif active_step != "workspace" and current_patient is not None:
            select_step("workspace", from_walkthrough=True)
        wt_refresh_all()

    def handle_page_back() -> None:
        step = wt_current_step()
        if step is not None and step.id == "back_to_cases":
            wt_completed_tasks[wt_index].add("back_to_cases")
            wt_go(1)
            return
        select_step("load")

    def wt_start(mode: Literal["demo", "real"]) -> None:
        nonlocal wt_active, wt_mode, wt_steps, wt_index
        if is_loading:
            ui.notify("Počkejte na načtení pacienta.", type="info")
            return
        if mode == "demo":
            available_ids = {item.case_id for item in cases if item.source_label == "parquet_good_examples"}
            if DEMO_CASES.keys() - available_ids:
                ui.notify("Některé ukázkové případy chybí v datové složce.", type="warning")
                return
        demo_patients.clear()
        wt_start_dialog.close()
        wt_active = True
        wt_mode = mode
        wt_steps = build_walkthrough_steps(mode)
        wt_index = 0
        wt_completed_tasks.clear()
        manual_xml_card.set_visibility(mode != "demo")
        search_input.set_enabled(mode != "demo")
        select_step("load", from_walkthrough=True)
        render_case_rows()
        wt_refresh_all()

    def wt_stop(*, completed: bool = False, completion_message: str = "Průvodce dokončen.") -> None:
        nonlocal wt_active, wt_steps, wt_index
        wt_active = False
        wt_steps = []
        wt_index = 0
        wt_completed_tasks.clear()
        manual_xml_card.set_visibility(True)
        search_input.set_enabled(True)
        render_case_rows()
        wt_refresh_all()
        update_chrome()
        if completed and not client.is_deleted:
            with client.content:
                ui.notify(completion_message, type="positive", classes="review-success-toast")

    # =========================================================
    # TOP BAR
    # =========================================================
    with ui.element("header").classes(
        "w-full min-h-14 flex flex-wrap items-center gap-2 px-2 py-2 shrink-0 border-b border-[#4d617e] "
        "bg-[#314056] sm:h-14 sm:flex-nowrap sm:gap-3 sm:px-4 sm:py-0"
    ).props('data-wt-target="top-bar"'):
        with ui.row(wrap=False).classes("items-center gap-2.5 sm:gap-3 min-w-0"):
            with ui.element("div").classes(
                "size-9 rounded-lg bg-gradient-to-br from-[#0b2265] to-[#1e3a8a] border border-[#68b5f0]/55 "
                "shadow-sm flex items-center justify-center shrink-0"
            ):
                ui.icon("add", size="22px").classes("text-[#68b5f0] font-bold").props('aria-hidden="true"')
            ui.label("CDC-Expert").classes("font-bold text-base text-[#ebf1f9] tracking-tight whitespace-nowrap")

        with ui.element("div").classes(
            "patient-status fnb-box flex min-w-0 max-w-[14rem] lg:max-w-[20rem] items-center rounded-full px-3.5 "
            "border border-[#4d617e] bg-[#243042] text-sm"
        ):
            patient_dot = ui.element("span").classes("mr-2 size-2.5 shrink-0 rounded-full")
            patient_pill_text = ui.label("Pacient nenačten").classes("truncate text-[#b3c3d9] font-medium")

        with ui.row().classes("header-actions ml-auto w-full items-center justify-end gap-1 sm:w-auto sm:shrink-0 sm:flex-nowrap sm:gap-2"):
            with ui.row(wrap=False).classes("shrink-0 items-center gap-1 sm:gap-2"):
                page_back_button = ui.button(
                    icon="arrow_back", color=None, on_click=handle_page_back
                ).props(
                    'flat dense no-caps aria-label="Zpět na výběr pacienta" title="Zpět na výběr pacienta" data-wt-click="page-back"'
                ).classes("w-8 rounded-md text-[#ebf1f9]")
                with ui.row(wrap=False).classes("shrink-0 items-center gap-1").props(
                    'role="group" aria-label="Velikost písma"'
                ):
                    for symbol, label, step in (("−", "Zmenšit písmo", -10), ("+", "Zvětšit písmo", 10)):
                        ui.button(symbol, color=None).props(
                            f'flat dense no-caps aria-label="{label}" title="{label}" data-font-step={step}'
                        ).classes(
                            "font-size-button w-8 rounded-md text-lg text-[#ebf1f9]"
                        ).on("click", js_handler="event => globalThis.changeFontSize(event.currentTarget)")

            with ui.button(
                "Průvodce",
                icon="help_outline",
                color=None,
                on_click=lambda: wt_start_dialog.open(),
            ).props("flat dense no-caps").classes(
                "px-3 rounded-md text-xs font-medium text-[#ebf1f9]"
            ):
                ui.tooltip("Spustí interaktivního průvodce aplikací na ukázkových nebo vlastních datech").props("delay=300")

            with ui.button(
                icon="settings",
                color=None,
                on_click=lambda: open_settings_dialog(),
            ).props('flat dense no-caps aria-label="Nastavení"').classes(
                "w-8 rounded-md text-[#ebf1f9]"
            ):
                ui.tooltip("Nastavení").props("delay=300")

    # =========================================================
    # MAIN SHELL: FLOATING ROUNDED SIDEBAR + CONTENT
    # =========================================================
    with ui.element("div").classes("app-main w-full flex flex-1 min-h-0 flex-col lg:flex-row no-wrap p-2.5 sm:p-4 gap-3 lg:gap-5"):
        # LEFT FLOATING SIDEBAR (Steps 1, 2, 3 + Walkthrough Board + Server FN Brno card)
        with ui.element("aside").classes(
            "wt-sidebar fnb-box w-full lg:w-56 rounded-xl border border-[#4d617e] bg-[#2a374b] p-3 flex flex-col no-wrap justify-between gap-4 shrink-0"
        ) as sidebar_el:
            with ui.column().classes("sidebar-navigation w-full gap-3 min-h-0 overflow-y-auto"):
                wt_board_header = ui.column().classes(
                    "w-full gap-1.5 rounded-lg border border-[#22d3ee]/40 bg-[#1e293b]/90 p-2.5"
                )
                wt_board_header.set_visibility(False)

                render_section_heading("Postup", "format_list_numbered")

                with ui.column().classes("w-full gap-1.5"):
                    with ui.row(wrap=False).classes(
                        "w-full items-center gap-1.5 rounded-md bg-[#243042] px-2 py-1 text-xs text-[#b3c3d9]"
                    ):
                        ui.icon("info_outline", size="14px").classes("shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
                        ui.label("Kliknutím na položku přepnete stránku.")
                    # Step 1
                    with ui.button(color=None, on_click=lambda: select_step("load")).props(
                        "flat no-caps align=between"
                    ).classes("step-btn w-full px-2.5 py-2 rounded-lg text-xs font-medium") as step1_btn:
                        with ui.row(wrap=False).classes("items-center gap-2.5"):
                            badge1 = ui.label("1").classes(
                                "w-5 h-5 rounded-full flex items-center justify-center font-bold text-xs"
                            )
                            ui.label("Výběr pacienta").classes("truncate")
                    wt_stage1_list = ui.column().classes("w-full gap-1 pl-2")
                    wt_stage1_list.set_visibility(False)

                    # Step 2
                    with ui.button(color=None, on_click=lambda: select_step("workspace")).props(
                        "flat no-caps align=between"
                    ).classes("step-btn w-full px-2.5 py-2 rounded-lg text-xs font-medium") as step2_btn:
                        with ui.row(wrap=False).classes("w-full items-center justify-between"):
                            with ui.row(wrap=False).classes("items-center gap-2.5 min-w-0"):
                                badge2 = ui.label("2").classes(
                                    "w-5 h-5 rounded-full flex items-center justify-center font-bold text-xs shrink-0"
                                )
                                ui.label("Zprávy & Predikce").classes("truncate")
                            lock2 = ui.icon("lock", size="14px").classes("text-[#b3c3d9]")
                    wt_stage2_list = ui.column().classes("w-full gap-1 pl-2")
                    wt_stage2_list.set_visibility(False)

                    # Step 3: Uložit změny
                    with ui.button(color=None, on_click=request_save).props(
                        'flat no-caps align=between data-wt-target="save-btn"'
                    ).classes("step-btn w-full px-2.5 py-2 rounded-lg text-xs font-semibold") as step3_btn:
                        with ui.row(wrap=False).classes("w-full items-center justify-between"):
                            with ui.row(wrap=False).classes("items-center gap-2.5 min-w-0"):
                                badge3 = ui.label("3").classes(
                                    "w-5 h-5 rounded-full flex items-center justify-center font-bold text-xs shrink-0"
                                )
                                ui.icon("save", size="15px").classes("text-emerald-300 shrink-0")
                                ui.label("Uložit změny").classes("truncate")
                            lock3 = ui.icon("lock", size="14px").classes("text-[#b3c3d9]")
                        ui.tooltip(
                            "Uloží aktuální stupně Clavien–Dindo a anotace."
                        ).props("delay=350")
                    wt_stage3_list = ui.column().classes("w-full gap-1 pl-2")
                    wt_stage3_list.set_visibility(False)
                    wt_stage4_list = ui.column().classes("w-full gap-1 pl-2")
                    wt_stage4_list.set_visibility(False)

            # Bottom Server FN Brno + AI Status Card
            with ui.element("div").classes(
                "case-support-card fnb-box w-full shrink-0 justify-center px-2.5 py-3 rounded-xl "
                "border border-[#4d617e] bg-gradient-to-b from-[#314056] to-[#243042] flex flex-col gap-2"
            ):
                with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                    with ui.row(wrap=False).classes("min-w-0 items-center gap-1.5"):
                        ui.icon("dns", size="14px").classes("shrink-0 text-[#68b5f0]")
                        ui.label("Server").classes("text-xs font-semibold text-[#ebf1f9]")
                    with ui.element("span").classes(
                        "inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-1.5 py-0.5 rounded-full "
                        "bg-sky-500/15 border border-sky-400/40 text-[#68b5f0] text-[11px] font-medium"
                    ).props('data-fnb-server-pill="true"'):
                        ui.element("span").classes("h-1.5 w-1.5 shrink-0 rounded-full bg-current").props('aria-hidden="true"')
                        ui.label("Spojeno").props('data-fnb-server-label="true"')
                with ui.row(wrap=False).classes("w-full items-center justify-between gap-2"):
                    with ui.row(wrap=False).classes("min-w-0 items-center gap-1.5"):
                        ui.icon("psychology", size="14px").classes("shrink-0 text-[#68b5f0]")
                        ui.label("AI model").classes("truncate text-xs font-semibold text-[#ebf1f9]")
                    with ui.element("span").classes(
                        "inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-1.5 py-0.5 rounded-full "
                        "bg-slate-500/20 border border-slate-400/35 text-[#b3c3d9] text-[11px] font-medium"
                    ).props('data-fnb-ai-pill="true"') as ai_status_pill:
                        ui.element("span").classes("h-1.5 w-1.5 shrink-0 rounded-full bg-current").props('aria-hidden="true"')
                        ai_status_label = ui.label("Ověřuji…")
                        ui.tooltip(
                            "Online = vzdálený inferenční server; Offline = lokální model nebo režim bez AI."
                        ).props("delay=300")
                with ui.row(wrap=False).classes("w-full items-center justify-between pt-2 border-t border-[#4d617e]/70 text-[11px] text-[#b3c3d9] font-mono"):
                    sidebar_source_path = ui.label("data / server").classes("truncate")
                    sidebar_sync_time = ui.label("--:--").classes("tabular-nums shrink-0")

        # RIGHT CONTENT COLUMN
        with ui.element("div").classes("flex-1 flex flex-col no-wrap min-w-0 min-h-0 gap-3"):
            # TOP DASHBOARD TABS (Seznam pacientů | Srovnání metod CDC)
            with ui.row(wrap=True).classes(
                "fnb-box w-full shrink-0 items-center gap-2 rounded-xl border border-[#4d617e] bg-[#2a374b] p-1.5"
            ).props('role="tablist" aria-label="Přepínač přehledu" data-wt-target="dashboard-tabs"') as dashboard_tabs_bar:
                tab_patients_btn = ui.button(
                    "Seznam pacientů",
                    icon="person_search",
                    color=None,
                    on_click=lambda: select_step("load"),
                ).props('flat dense no-caps role="tab"').classes(
                    "step-btn h-9 rounded-lg px-3.5 text-xs font-semibold"
                )
                tab_cohorts_btn = ui.button(
                    "Srovnání metod (CDC)",
                    icon="analytics",
                    color=None,
                    on_click=lambda: select_step("cohorts"),
                ).props('flat dense no-caps role="tab" data-wt-click="cohorts-tab"').classes(
                    "step-btn h-9 rounded-lg px-3.5 text-xs font-semibold"
                )
                with tab_cohorts_btn:
                    ui.tooltip(
                        "Objektivní porovnání komplikací Clavien–Dindo napříč datasetem podle operačních metadat (OPE.Protokol)."
                    ).props("delay=300")
                if FN_BRNO_LOGO_DATA_URI:
                    ui.html(
                        f'<img src="{FN_BRNO_LOGO_DATA_URI}" alt="FN Brno" class="fnb-easter-logo" draggable="false" />',
                        sanitize=False,
                    ).classes("hidden sm:block ml-auto pr-2 shrink-0")

            # STEP 1: PATIENT LIST + MANUAL XML
            with ui.element("main").classes("w-full flex-1 flex flex-col no-wrap gap-4 min-h-0").props(
                'data-wt-target="case-picker"'
            ) as view_load:
                with ui.element("div").classes(
                    "fnb-box flex-1 flex flex-col no-wrap min-h-0 rounded-xl border border-[#4d617e] bg-[#314056] p-5 gap-4"
                ):
                    with ui.row().classes("w-full items-center justify-between gap-3 border-b border-[#4d617e] pb-3.5"):
                        with ui.row(wrap=False).classes("min-w-0 items-center gap-3"):
                            ui.icon("person_search", size="20px").classes(
                                "size-9 shrink-0 justify-center rounded-lg border border-[#68b5f0]/35 "
                                "bg-[#243042] text-[#68b5f0]"
                            ).props('aria-hidden="true"')
                            with ui.column().classes("min-w-0 gap-0.5"):
                                ui.label("1. Výběr pacienta").classes(
                                    "text-lg font-semibold text-[#ebf1f9]"
                                ).props('role="heading" aria-level="2"')
                                ui.label("Vyberte pacienta ze seznamu nebo nahrajte XML níže.").classes("text-xs text-[#b3c3d9]")
                        with ui.row(wrap=False).classes("w-full min-w-0 items-center gap-2 sm:w-auto"):
                            search_input = ui.input(
                                placeholder="Hledat ID pacienta…",
                                on_change=lambda _: render_case_rows(),
                            ).props('dense outlined dark clearable debounce=150 aria-label="Hledat ID pacienta"').classes(
                                "min-w-0 flex-1 text-xs sm:w-56 sm:flex-none"
                            )
                            with ui.button(icon="refresh", color=None, on_click=refresh_case_list).props(
                                'flat dense aria-label="Obnovit seznam pacientů"'
                            ).classes("case-refresh-button h-10 w-10 shrink-0 rounded-md text-[#ebf1f9]"):
                                ui.tooltip("Obnovit seznam pacientů").props("delay=300")

                    with ui.element("div").classes(
                        "case-list flex-1 overflow-y-auto rounded-lg border border-[#4d617e] bg-[#243042] "
                        "min-h-[12rem] max-h-[60vh] lg:max-h-[calc(100vh-20.5rem)]"
                    ):
                        with ui.element("div").classes(
                            f"{CASE_TABLE_COLUMNS} sticky top-0 z-10 w-full min-w-[28rem] px-4 py-2 border-b border-[#4d617e] bg-[#243042] text-xs font-medium text-[#b3c3d9]"
                        ):
                            with ui.row().classes("min-w-0 items-center gap-x-3 gap-y-1"):
                                ui.label("Pacient").classes("pl-9")
                                with ui.button("Klikněte na řádek", icon="info_outline", color=None).props(
                                    'unelevated dense no-caps size=sm aria-haspopup="true"'
                                ).classes(
                                    "max-w-full rounded-md border border-[#f4bc54] bg-[#f4bc54] px-2 "
                                    "font-semibold text-[#2e210b]"
                                ):
                                    with ui.menu().props('anchor="bottom left" self="top left"').classes(
                                        "max-w-xs rounded-lg border border-[#4d617e] bg-[#314056] p-3 text-sm text-[#ebf1f9]"
                                    ):
                                        ui.label("Pacienta otevřete kliknutím na jeho řádek v tabulce.")
                            ui.label("Poslední zpráva")
                            ui.label("Poslední uložení")
                        case_list_container = ui.column().classes("w-full min-w-[28rem] gap-0")

                    with ui.column().classes("w-full gap-1.5 pt-2 border-t border-[#4d617e]").props('role="status"') as batch_progress_box:
                        batch_stage = ui.label("Načítání…").classes("text-xs font-medium text-[#ebf1f9]")
                        ui.linear_progress(show_value=False).props("indeterminate color=light-blue-4").classes("w-full")
                    batch_progress_box.set_visibility(False)

                # Bottom-anchored Manual XML card
                with ui.element("div").classes(
                    "case-support-card manual-xml-card fnb-box shrink-0 rounded-xl border border-[#4d617e] "
                    "bg-[#314056] p-5 sm:px-6 lg:py-3 flex flex-wrap items-center justify-between gap-4"
                ) as manual_xml_card:
                    with ui.column().classes("min-w-0 flex-1 basis-56 gap-0.5"):
                        render_section_heading("Ruční načtení (XML)", "upload_file", large=True)
                        with ui.row(wrap=False).classes(
                            "ml-2 max-w-full items-center gap-1.5 rounded-md bg-[#243042] px-2 py-1 text-xs text-[#b3c3d9]"
                        ):
                            ui.icon("info_outline", size="14px").classes("shrink-0").props('aria-hidden="true"')
                            ui.label(
                                "Zadejte cestu k XML nebo vyberte soubory."
                                if allow_local_xml_path else "Vyberte jeden nebo více XML souborů ze stejného případu."
                            )
                    with ui.row(wrap=False).classes("w-full min-w-0 items-center justify-end gap-2 sm:w-auto"):
                        if allow_local_xml_path:
                            xml_path_input = ui.input(placeholder=r"C:\…\zprava.xml").props(
                                'dense outlined dark clearable aria-label="Cesta k souboru XML"'
                            ).classes("xml-path-input min-w-0 flex-1 text-xs sm:w-64 lg:w-72 xl:w-96").on("keydown.enter", load_xml_path)
                        with ui.column().classes("w-36 max-w-full shrink-0").props('data-wt-click="xml-upload-btn"'):
                            xml_upload = ui.upload(
                                multiple=True,
                                auto_upload=True,
                                on_multi_upload=handle_xml_upload,
                                on_rejected=lambda: ui.notify("Vyberte pouze soubory ve formátu XML.", type="warning"),
                            ).props('accept=".xml" flat').classes("xml-upload")
                            xml_upload.add_slot("header", f"""
                                <q-btn unelevated dense no-caps icon="upload_file" label="Načíst XML"
                                       class="{CASE_ACTION_BUTTON_CLASSES} xml-upload-button w-full"
                                       :loading="props.isUploading" @click="props.pickFiles">
                                    <q-uploader-add-trigger />
                                </q-btn>
                            """)
                            xml_upload.on("failed", lambda: ui.notify("Nahrávání XML souborů se nezdařilo.", type="negative"), args=[])
                            xml_upload.on("finish", lambda: xml_upload.reset(), args=[])
                            if allow_local_xml_path:
                                xml_path_button = ui.button("Načíst XML", icon="upload_file", color=None, on_click=load_xml_path).props(
                                    "unelevated dense no-caps"
                                ).classes(f"{CASE_ACTION_BUTTON_CLASSES} xml-upload-button w-full")
                                xml_path_button.set_visibility(False)
                                xml_path_input.bind_value_to(xml_path_button, "visible", forward=lambda path: bool((path or "").strip()))
                                xml_path_input.bind_value_to(xml_upload, "visible", forward=lambda path: not (path or "").strip())

            # STEP 2: WORKSPACE HOST
            with ui.element("div").classes("patient-workspace w-full flex-1 flex flex-col no-wrap min-h-0") as view_workspace:
                workspace_host = ui.column().classes("w-full flex-1 min-h-0 gap-0")
            view_workspace.set_visibility(False)

            # COHORT COMPARISON VIEW
            with ui.element("div").classes("w-full flex-1 flex flex-col no-wrap min-h-0").props(
                'data-wt-target="cohorts-view"'
            ) as view_cohorts:
                cohorts_host = ui.column().classes("w-full flex-1 min-h-0 gap-0")
            view_cohorts.set_visibility(False)

    timeline_panel = ui.element("footer").classes("workspace-timeline w-full shrink-0 px-4 pb-4")
    timeline_panel.set_visibility(False)

    # SAVE CONFIRMATION MODAL
    with ui.dialog() as save_dialog, ui.card().classes(
        "w-full max-w-md gap-4 rounded-xl border border-[#68b5f0]/60 bg-[#314056] p-5 text-[#ebf1f9]"
    ):
        with ui.row(wrap=False).classes("items-start gap-3"):
            with ui.element("span").classes(
                "w-9 h-9 rounded-lg bg-[#243042] border border-[#4d617e] text-[#68b5f0] flex items-center justify-center shrink-0"
            ):
                ui.icon("save", size="20px")
            with ui.column().classes("gap-1"):
                ui.label("Uložit změny?").classes("text-base font-semibold text-[#ebf1f9]")
                save_review_desc = ui.label().classes("text-xs text-[#b3c3d9]")

        with ui.row().classes("w-full items-center justify-end gap-2 pt-1"):
            ui.button("Odejít bez uložení", icon="exit_to_app", color=None, on_click=discard_and_leave).props(
                "flat dense no-caps"
            ).classes(
                "h-9 rounded-lg border border-[#8293ae] bg-[#243042] px-3 text-xs font-semibold "
                "text-[#ebf1f9] hover:bg-[#3a4b64]"
            )
            ui.button("Zůstat zde", color=None, on_click=save_dialog.close).props("flat dense no-caps autofocus").classes(
                f"h-9 rounded-lg px-3 text-xs {DIALOG_CLOSE_BUTTON_CLASSES}"
            )
            ui.button("Ano, uložit", color=None, on_click=confirm_save).props(
                "unelevated dense no-caps"
            ).classes(f"{CASE_ACTION_BUTTON_CLASSES} border-[#75bd9a] bg-[#8dd1ae] text-[#173a2a]")

    # WALKTHROUGH FLOATING POPOVER
    wt_popover = ui.column().classes(
        "wt-popover gap-3 rounded-xl border-2 border-[#68b5f0] bg-[#1b273b] p-4 text-[#ebf1f9]"
    ).props('data-wt-popover="true" role="dialog" aria-label="Krok průvodce"')
    wt_popover.set_visibility(False)

    # WALKTHROUGH START / MODE DIALOG
    guide_button_classes = "h-10 w-44 max-w-full rounded-lg px-3 text-xs"

    def guide_info(text: str) -> None:
        with ui.row(wrap=False).classes(
            "w-full items-start gap-2 rounded-md bg-[#243042]/75 px-2.5 py-1.5 text-xs text-[#b3c3d9]"
        ):
            ui.icon("info_outline", size="16px").classes("mt-0.5 shrink-0 text-[#68b5f0]").props('aria-hidden="true"')
            ui.label(text)

    with ui.dialog() as wt_start_dialog, ui.card().classes(
        "w-full max-w-lg gap-4 rounded-xl border border-[#68b5f0]/70 bg-[#243042] p-5 text-[#ebf1f9]"
    ):
        with ui.row(wrap=False).classes("items-start gap-3"):
            with ui.element("span").classes(
                "w-10 h-10 rounded-lg bg-[#0b2265] border border-[#68b5f0]/60 text-[#68b5f0] flex items-center justify-center shrink-0"
            ):
                ui.icon("explore", size="22px")
            with ui.column().classes("gap-1"):
                ui.label("Interaktivní průvodce aplikací").classes("text-base font-bold text-[#ebf1f9]")
                guide_info(
                    "Chcete projít celou aplikací krok za krokem — od výběru dat až po uložení změn? "
                    "Ostatní části obrazovky se ztmaví, aby bylo jasné, kde právě pracovat."
                )

        with ui.column().classes("w-full gap-2.5"):
            with ui.element("div").classes(
                "fnb-box w-full rounded-xl border border-[#22d3ee]/60 bg-[#314056] p-3.5 flex flex-col items-start gap-3"
            ):
                with ui.column().classes("gap-1 min-w-0"):
                    with ui.row(wrap=False).classes("items-center gap-2"):
                        ui.icon("science", size="18px").classes("text-[#22d3ee] shrink-0").props('aria-hidden="true"')
                        ui.label("Ukázková data (dva syntetické případy)").classes("text-sm font-semibold text-[#ebf1f9]")
                    ui.label(
                        "Vyzkoušíte časovou osu, zvýraznění textu, srovnání ukázkových predikcí, "
                        "ruční stupeň, uložení nanečisto i srovnání metod (CDC) z metadat."
                    ).classes("text-xs leading-relaxed text-[#b3c3d9]")
                ui.button("Spustit ukázku", icon="play_arrow", color=None, on_click=lambda: wt_start("demo")).props(
                    "unelevated dense no-caps"
                ).classes(f"{guide_button_classes} bg-[#22d3ee] text-[#0c1220] font-bold")

            with ui.element("div").classes(
                "fnb-box w-full rounded-xl border border-[#68b5f0]/55 bg-[#314056] p-3.5 flex flex-col items-start gap-3"
            ):
                with ui.column().classes("gap-1 min-w-0"):
                    with ui.row(wrap=False).classes("items-center gap-2"):
                        ui.icon("folder_shared", size="18px").classes("text-[#68b5f0] shrink-0").props('aria-hidden="true"')
                        ui.label("Vlastní / reálná data").classes("text-sm font-semibold text-[#ebf1f9]")
                    ui.label(
                        "Provede vás vaším vlastním datasetem (výběr ze seznamu nebo nahrání XML) až po uložení."
                    ).classes("text-xs leading-relaxed text-[#b3c3d9]")
                ui.button("Spustit na datech", icon="folder_open", color=None, on_click=lambda: wt_start("real")).props(
                    "unelevated dense no-caps"
                ).classes(f"{guide_button_classes} bg-[#68b5f0] text-[#0c1220] font-bold")

        with ui.row().classes("w-full items-center justify-end gap-2 pt-1"):
            ui.button("Zavřít", icon="close", color=None, on_click=wt_start_dialog.close).props("flat dense no-caps").classes(
                f"{guide_button_classes} {DIALOG_CLOSE_BUTTON_CLASSES}"
            )

    def apply_light_mode(enabled: bool) -> None:
        if client.is_deleted:
            return
        action = "add" if enabled else "remove"
        theme = "light" if enabled else "dark"
        client.run_javascript(
            f"document.documentElement.classList.{action}('light-mode'); localStorage.setItem('fnb-theme', '{theme}');"
        )

    def apply_language(lang: str) -> None:
        nonlocal current_lang
        current_lang = "en" if lang == "en" else "cs"
        if refresh_cohorts_view is not None:
            refresh_cohorts_view()
        if not client.is_deleted:
            client.run_javascript(f"globalThis.setFnbLang?.('{current_lang}');")

    async def open_settings_dialog() -> None:
        nonlocal current_lang
        try:
            is_light = await client.run_javascript("document.documentElement.classList.contains('light-mode')")
            light_mode_switch.set_value(bool(is_light))
            saved_lang = await client.run_javascript("globalThis.getFnbLang?.() || 'cs'")
            current_lang = "en" if saved_lang == "en" else "cs"
            lang_toggle.set_value(current_lang)
        except Exception:
            pass
        settings_dialog.open()

    # SETTINGS DIALOG
    with ui.dialog() as settings_dialog, ui.card().classes(
        "w-full max-w-sm gap-4 rounded-xl border border-[#68b5f0]/70 bg-[#243042] p-5 text-[#ebf1f9]"
    ):
        with ui.row(wrap=False).classes("w-full items-center justify-between"):
            with ui.row(wrap=False).classes("items-center gap-2"):
                ui.icon("settings", size="20px").classes("text-[#68b5f0]")
                ui.label("Nastavení").classes("text-base font-bold text-[#ebf1f9]")
            ui.button(icon="close", color=None, on_click=settings_dialog.close).props(
                'flat dense round size=sm aria-label="Zavřít nastavení" title="Zavřít nastavení"'
            ).classes(
                "text-[#b3c3d9]"
            )

        with ui.element("div").classes(
            "w-full rounded-xl border border-[#4d617e] bg-[#314056] p-3.5 flex items-center justify-between gap-3"
        ):
            with ui.column().classes("gap-0.5 min-w-0"):
                ui.label("Světlý režim").classes("text-sm font-semibold text-[#ebf1f9]")
                ui.label("Přepne aplikaci z tmavého do světlého vzhledu.").classes("text-xs text-[#b3c3d9]")
            light_mode_switch = ui.switch(
                value=False,
                on_change=lambda e: apply_light_mode(bool(e.value)),
            ).props("color=light-blue-5")

        with ui.element("div").classes(
            "w-full rounded-xl border border-[#4d617e] bg-[#314056] p-3.5 flex items-center justify-between gap-3"
        ):
            with ui.column().classes("gap-0.5 min-w-0"):
                ui.label("Jazyk / Language").classes("text-sm font-semibold text-[#ebf1f9]")
                ui.label("Přepne rozhraní mezi češtinou (CZ) a angličtinou (EN).").classes("text-xs text-[#b3c3d9]")
            lang_toggle = ui.toggle(
                {"cs": "CZ", "en": "EN"},
                value="cs",
                on_change=lambda e: apply_language(str(e.value or "cs")),
            ).props("dense unelevated no-caps toggle-color=light-blue-5 color=blue-grey-9 text-color=white")

        with ui.row().classes("w-full items-center justify-between pt-1"):
            easter_clicks = {"n": 0}

            async def trigger_watermark_easter_egg() -> None:
                if not FN_BRNO_LOGO_DATA_URI or client.is_deleted:
                    return
                easter_clicks["n"] += 1
                if easter_clicks["n"] < 5:
                    return
                easter_clicks["n"] = 0
                active = await client.run_javascript(
                    "(() => { const on = document.documentElement.classList.toggle('fnb-watermark'); "
                    "localStorage.setItem('fnb-watermark', on ? '1' : '0'); return on; })()"
                )
                ui.notify(
                    "Vodoznak FN Brno aktivován." if active else "Vodoznak FN Brno skryt.",
                    type="info",
                )

            ui.label("FN Brno · v1.0").classes(
                "text-[11px] text-[#8796ab] select-none cursor-pointer hover:text-[#b3c3d9]"
            ).on("click", trigger_watermark_easter_egg)
            ui.button("Zavřít", icon="close", color=None, on_click=settings_dialog.close).props("flat dense no-caps").classes(
                f"px-3.5 py-1.5 rounded-lg text-xs {DIALOG_CLOSE_BUTTON_CLASSES}"
            )

    async def refresh_ai_status() -> None:
        if client.is_deleted:
            return
        remote = await run.io_bound(get_remote_model)
        if client.is_deleted:
            return
        if remote is not None:
            ai_status_label.set_text("Online")
            ai_status_pill.classes(
                replace="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-1.5 py-0.5 rounded-full "
                "bg-emerald-500/15 border border-emerald-400/35 text-[#4ade80] text-[11px] font-medium"
            )
        else:
            ai_status_label.set_text("Offline")
            ai_status_pill.classes(
                replace="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-1.5 py-0.5 rounded-full "
                "bg-amber-500/15 border border-amber-400/40 text-amber-300 text-[11px] font-medium"
            )

    ui.timer(0.2, refresh_ai_status, once=True)
    ui.timer(15.0, refresh_ai_status)

    render_case_rows()
    update_chrome()


async def preload_model() -> None:
    """Load the checkpoint when the server starts so the first case opens without the model-load delay."""
    remote = await run.io_bound(get_remote_model)
    if remote is not None:
        LOGGER.info("Using inference server %s; local model not loaded", remote.base_url)
        return
    if not CHECKPOINT.is_file():
        LOGGER.warning("Checkpoint %s not found; skipping model preload", CHECKPOINT)
        return
    try:
        await run.io_bound(get_local_model)
        LOGGER.info("Local model loaded from %s", CHECKPOINT)
    except Exception:
        LOGGER.exception("Model preload failed; it will be retried when a case is opened")


app.on_startup(preload_model)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        host="127.0.0.1",
        port=8080,
        title="Komplikace mezi řádky · FN Brno",
        storage_secret=os.environ.get("FNB_STORAGE_SECRET") or secrets.token_hex(32),
    )
