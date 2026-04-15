from pydantic import BaseModel
from typing import Optional, List
from enum import Enum


class TaskStage(str, Enum):
    QUEUED = "queued"
    SEPARATING = "separating"
    TRANSCRIBING = "transcribing"
    FORMATTING = "formatting"
    DONE = "done"
    ERROR = "error"


class TaskProgress(BaseModel):
    task_id: str
    stage: TaskStage
    progress: int
    message: str = ""
    data: Optional[dict] = None


class UploadResponse(BaseModel):
    task_id: str
    status: str
    filename: str
