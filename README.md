# OMR Answer Checker

A browser-only OMR sheet checker. Upload a student's OMR sheet (photo or PDF), set the answer key, subjects and marking, and press Check OMR.

## Features
- Auto grid detection (no manual corner dragging) with fallback handles
- Answer key by OMR scan, file upload (.xlsx, .csv, .txt, PDF with text) or type/paste
- Statuses: Answer, Multiple Marked, Invalid Mark, Unanswered, Needs Review
- Name, roll and mobile decoded from bubble grids
- Subject-wise marks, negative marking, analysis and charts
- Batch checking, CSV/Excel/PDF/PNG exports, WhatsApp share

## Run
Open `index.html` in Chrome or Edge. No server needed.
To host for free: push this folder to GitHub, then Settings → Pages → Deploy from branch `main` / root.

## Limits
- Runs fully in the browser; nothing is stored after refresh
- Reads page 1 of a PDF only
