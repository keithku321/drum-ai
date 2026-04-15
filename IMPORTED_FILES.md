# Imported Files

Files copied from `C:\Users\User\Downloads\files` on 2026-04-06 are stored inside this repository in two non-breaking locations:

- `frontend/public/prototypes/coursehub/`
- `backend/imported/claude_pipeline/`

Files copied from `C:\Users\User\Downloads\aaa` on 2026-04-06 are stored here:

- `backend/imported/aaa_improvements/`
- `backend/imported/aaa_benchmark_ml/`

Notes:

- The HTML/CSS files are a standalone "CourseHub" prototype and do not match the Drum AI product, so they are kept as static reference assets instead of replacing the main frontend.
- The Python files are preserved as Claude-generated pipeline references. The active Drum AI backend continues to use `backend/app/` because that code already matches the current FastAPI/Celery/Redis integration.
- The active backend now exposes `GET /score/{task_id}` and `POST /score/{task_id}` so the project structure is consistent with the documented score flow.
- The active backend now incorporates the `aaa` improvements directly in `backend/app/pipeline/`: lossless WAV stems, multi-label drum detection, and expanded tom/rim instrument support.
- The `4.*` benchmark evaluator is integrated as `backend/app/benchmark_eval.py`, and the `5/*` CRNN code is integrated as `backend/app/ml/`.
- The repository now includes `backend/app/musescore_to_json.py`, `backend/app/midi_to_json.py`, and `backend/app/batch_scores_to_json.py` for turning MuseScore or MIDI drum scores into benchmark-ready JSON ground truth.
- The sample confusion matrix image is stored at `backend/docs/benchmark/confusion_matrix_example.png`.
