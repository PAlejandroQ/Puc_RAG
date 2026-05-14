from pathlib import Path
import json

from commom.Base import Base
from commom.evaluation.metrics import Metrics


class Evaluation(Base):

    @classmethod
    def eval(cls, metric: Metrics, model_anwsers: dict[str, dict], question_references: list[dict], config: dict[str]):

        dataset = metric.prepare_dataset(
            model_anwsers=model_anwsers,
            question_references=question_references
        )

        return metric.evaluate(dataset, config)