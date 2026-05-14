import re
import logging
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas import EvaluationDataset, evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    LLMContextRecall,
    Faithfulness,
    FactualCorrectness
)

from commom.evaluation.metrics.Metrics import Metrics

logger = logging.getLogger(__name__)


class RagasEval(Metrics):

    def __init__(self, llm: Ollama, embeddings_model: OllamaEmbeddings):
        self.evaluator_llm = LangchainLLMWrapper(llm)
        self.embeddings_model = embeddings_model

    def evaluate(self, evaluation_dataset: EvaluationDataset, config: dict[str]):
        config = RunConfig(**config)
        result = evaluate(
            dataset=evaluation_dataset,
            metrics=[
                LLMContextRecall(),
                Faithfulness(),
                FactualCorrectness()
            ],
            llm=self.evaluator_llm,
            embeddings=self.embeddings_model,
            return_executor=True,
            run_config=config
        )
        return result

    @classmethod
    def prepare_dataset(cls, model_anwsers: dict[str, dict], question_references: list[dict]):
        dataset = []
        for question_info in question_references:
            index = question_info['id']
            key = f"{index:04d}"

            if key not in model_anwsers:
                continue

            response = model_anwsers[key]

            question = question_info['pregunta']
            answer   = cls.pre_process(response['answer'])
            reference_answer = question_info['respuesta']
            retrieved_docs   = [doc['content'] for doc in response['source_documents']]

            dataset.append({
                "user_input": question,
                "retrieved_contexts": retrieved_docs,
                "response": answer,
                "reference": reference_answer
            })

        return EvaluationDataset.from_list(dataset)
