from dataclasses import dataclass, field
from typing import Optional
from transformers import TrainingArguments

@dataclass
class DistilTrainingArguments(TrainingArguments):
    teacher_temp: float = field(default=1.0, metadata={"help": "Temperature for the teacher model."})
    student_temp: float = field(default=1.0, metadata={"help": "Temperature for the student model."})