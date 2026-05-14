import re
from abc import ABC, abstractmethod


class Metrics(ABC):

    @abstractmethod
    def evaluate(self, evaluation_dataset) -> dict:
        """Calcula la métrica para un sample"""
        pass

    @abstractmethod
    def prepare_dataset(cls, model_anwsers: dict[str, dict], question_references: list[dict]):
        """Nombre de la métrica"""
        pass

    @staticmethod
    def pre_process(text: str) -> str:
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()