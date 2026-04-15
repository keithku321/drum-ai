"""Entry point for the Celery worker process."""
from app.tasks import celery_app  # noqa: F401 – imported for side-effects
